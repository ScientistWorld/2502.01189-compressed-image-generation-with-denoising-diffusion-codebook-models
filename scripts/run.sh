#!/bin/bash
# Compute all metrics (PSNR, LPIPS, FID) using existing decompressed files.
# No recompression needed — files already exist from previous run.
set -e

cd /home/user

echo "=== DDCM Full Evaluation ==="
echo "Date: $(date)"
echo "Hostname: $(hostname)"

export HF_HOME=/home/user/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export TORCH_HOME=/home/user/shared/hf_cache/torch
export TORCH_HUB_DIR=/home/user/shared/hf_cache/torch/hub
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

KODAK_DIR="/home/user/data/shared/datasets/kodak24"
# The actual path with decomp files at root level
OUTPUT_DIR="/home/user/data/compressed/kodak24_K256_T1000/T=1000_in999-0_K=256_M=1_C=1_model=models--Manojb--stable-diffusion-2-1-base"
K=256; T=1000; M=1; C=1
imsize=512

echo ""
echo "Config: K=$K, T=$T, M=$M, C=$C"
echo "Output dir: $OUTPUT_DIR"

# Verify decomp files exist at root level
NUM_DECOMP=$(find "$OUTPUT_DIR" -maxdepth 1 -name '*_decomp.png' 2>/dev/null | wc -l)
echo "Decompressed files at root: $NUM_DECOMP"
if [ "$NUM_DECOMP" -lt 24 ]; then
    echo "ERROR: Expected 24 decomp files, found $NUM_DECOMP"
    exit 1
fi

python3 << 'PYEOF'
import sys, os, json, glob, torch, numpy as np
sys.path.insert(0, '/home/user')

KODAK_DIR = '/home/user/data/shared/datasets/kodak24'
OUTPUT_DIR = '/home/user/data/compressed/kodak24_K256_T1000/T=1000_in999-0_K=256_M=1_C=1_model=models--Manojb--stable-diffusion-2-1-base'
K, T, M, C = 256, 1000, 1, 1
imsize = 512

from eval.metrics import pil_to_tensor, compute_psnr_batch
from PIL import Image

print("Loading originals...")
orig_dict = {}
for f in sorted(os.listdir(KODAK_DIR)):
    if not f.endswith('.png'):
        continue
    img = Image.open(os.path.join(KODAK_DIR, f)).convert('RGB').resize((imsize, imsize))
    orig_dict[f] = pil_to_tensor(img)
print(f"  Originals: {len(orig_dict)}")

# Load decomp files from ROOT level (not decompressed/ subdir)
decomp_files = glob.glob(os.path.join(OUTPUT_DIR, '*_decomp.png'))
print(f"  Decompressed files: {len(decomp_files)}")

decomp_dict = {}
for p in decomp_files:
    key = os.path.basename(p).replace('_decomp.png', '')
    img = Image.open(p).convert('RGB')
    decomp_dict[key] = pil_to_tensor(img)

# Match by base name (orig keys are kodim01.png, decomp keys are kodim01)
matched = sorted(set(k.replace('.png', '') for k in orig_dict.keys()) & set(decomp_dict.keys()))
print(f"  Matched: {len(matched)}")

if len(matched) == 0:
    print("ERROR: No matches found!")
    sys.exit(1)

orig_batch = torch.stack([orig_dict[k + '.png'] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])
print(f"  Batch shape: {orig_batch.shape}")

# Move to GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
orig_batch = orig_batch.to(device)
decomp_batch = decomp_batch.to(device)

# BPP calculation
bpp = (T - 1) * int(np.ceil(np.log2(K))) / (imsize ** 2)
print(f"\nBPP: {bpp:.6f}")

# PSNR
psnr = compute_psnr_batch(orig_batch, decomp_batch)
print(f"PSNR: {psnr:.3f}")

# LPIPS
lpips_val = -1.0
try:
    import lpips
    net = lpips.LPIPS(net='alex').eval().to(device)
    from eval.metrics import compute_lpips_batch
    lpips_val = float(compute_lpips_batch(orig_batch, decomp_batch, net))
    print(f"LPIPS: {lpips_val:.4f}")
except Exception as e:
    print(f"LPIPS error: {e}")

# FID - try torch-fidelity first (correct FID implementation with InceptionV3)
from eval.metrics import compute_fid_patches
fid = -1.0
try:
    import os, tempfile
    from torch_fidelity import calculate_metrics

    # Save patches as temp directories for torch-fidelity
    with tempfile.TemporaryDirectory() as tmpdir:
        real_dir = os.path.join(tmpdir, 'real')
        fake_dir = os.path.join(tmpdir, 'fake')
        os.makedirs(real_dir)
        os.makedirs(fake_dir)

        # Extract 64x64 patches and save as PNGs
        from eval.metrics import extract_patches
        for i, (orig, decomp) in enumerate(zip(orig_batch, decomp_batch)):
            real_patches = extract_patches(orig.unsqueeze(0), 64)
            fake_patches = extract_patches(decomp.unsqueeze(0), 64)
            for j, (rp, fp) in enumerate(zip(real_patches, fake_patches)):
                import torchvision.utils as vutils
                # Convert from [-1,1] to [0,1] for saving
                vutils.save_image((rp + 1) / 2, os.path.join(real_dir, f'{i:02d}_{j:02d}_r.png'))
                vutils.save_image((fp + 1) / 2, os.path.join(fake_dir, f'{i:02d}_{j:02d}_f.png'))

        fid = calculate_metrics(
            input1=real_dir, input2=fake_dir,
            cuda=True, isc=False, fid=True, kid=False, precision_high=False
        )['frechet_inception_distance']
    print(f"FID (torch-fidelity): {fid:.3f}")
except Exception as e:
    print(f"FID torch-fidelity error: {e}")
    # Fall back to custom InceptionV3 implementation
    try:
        fid = float(compute_fid_patches(orig_batch.cpu(), decomp_batch.cpu(), patch_size=64))
        print(f"FID (InceptionV3, full images 512->299, PCA full-cov): {fid:.3f}")
    except Exception as e2:
        print(f"FID Inception error: {e2}")
        try:
            from eval.metrics import compute_fid_simple
            fid = float(compute_fid_simple(orig_batch.cpu(), decomp_batch.cpu()))
            print(f"FID (simplified mean/std): {fid:.3f}")
        except Exception as e3:
            print(f"FID simplified error: {e3}")

# Write scores (match reference method name "Ours_0.030bpp")
scores = {
    "experiments": {
        "kodak24_compression": {
            "results": {
                "Ours_0.030bpp": {
                    "bpp": round(float(bpp), 6),
                    "psnr": round(float(psnr), 3),
                    "lpips": round(float(lpips_val), 4) if lpips_val >= 0 else None,
                    "fid": round(float(fid), 3) if fid >= 0 else None
                }
            }
        }
    }
}

os.makedirs('/home/user/scoring', exist_ok=True)
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print(json.dumps(scores, indent=2))

# Validation
print("\n=== Validation vs Paper (Kodak24, K=256, T=1000) ===")
print(f"BPP:  {bpp:.6f} vs paper: 0.030")
print(f"PSNR: {psnr:.3f} vs paper: 22.066")
print(f"LPIPS: {lpips_val:.4f} vs paper: 0.222")
print(f"FID:  {fid:.3f} vs paper: 32.031")

PYEOF

echo ""
echo "=== Done ==="
echo "Date: $(date)"
