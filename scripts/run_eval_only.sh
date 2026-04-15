#!/bin/bash
# Evaluation-only: skips compression+decompression, uses existing files.
set -e

cd /home/user

export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

KODAK_DIR="/home/user/data/shared/datasets/kodak24"
OUTPUT_DIR="/home/user/data/compressed/kodak24_K256_T1000"
K=256; T=1000; M=1; C=1
imsize=512

echo "=== DDCM Evaluation Only ==="
echo "Date: $(date)"
echo "Config: K=$K, T=$T, M=$M, C=$C"

# Verify decomp files exist
NUM_DECOMP=$(find "$OUTPUT_DIR" -name '*_decomp.png' 2>/dev/null | wc -l)
echo "Decompressed files found: $NUM_DECOMP"

python3 << PYEOF
import sys, os, json, torch, numpy as np, glob
from PIL import Image
sys.path.insert(0, '/home/user')

KODAK_DIR = '$KODAK_DIR'
OUTPUT_DIR = '$OUTPUT_DIR'
K, T, M, C = $K, $T, $M, $C
imsize = $imsize

# Load originals
from eval.metrics import pil_to_tensor
orig_dict = {}
for f in sorted(os.listdir(KODAK_DIR)):
    if not f.endswith('.png'):
        continue
    img = Image.open(os.path.join(KODAK_DIR, f)).convert('RGB').resize((imsize, imsize))
    orig_dict[f] = pil_to_tensor(img)
print(f"Originals: {len(orig_dict)}")

# Load decomp files (prefer decompressed/ subdirectory)
decomp_files = glob.glob(os.path.join(OUTPUT_DIR, '**', 'decompressed', '*_decomp.png'), recursive=True)
if len(decomp_files) == 0:
    decomp_files = glob.glob(os.path.join(OUTPUT_DIR, '**', '*_decomp.png'), recursive=True)
print(f"Decompressed: {len(decomp_files)}")

decomp_dict = {}
for p in decomp_files:
    key = os.path.basename(p).replace('_decomp.png', '')
    img = Image.open(p).convert('RGB')
    decomp_dict[key] = pil_to_tensor(img)

matched = sorted(set(k.replace('.png', '') for k in orig_dict.keys()) & set(decomp_dict.keys()))
print(f"Matched: {len(matched)}")

orig_batch = torch.stack([orig_dict[k + '.png'] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

# BPP
bpp = (T - 1) * int(np.ceil(np.log2(K))) / (imsize ** 2)
print(f"BPP: {bpp:.6f}")

# PSNR
from eval.metrics import compute_psnr_batch
psnr = compute_psnr_batch(orig_batch, decomp_batch)
print(f"PSNR: {psnr:.3f}")

# LPIPS
lpips_val = -1.0
try:
    import lpips
    net = lpips.LPIPS(net='alex').eval()
    if torch.cuda.is_available():
        orig_batch = orig_batch.cuda()
        decomp_batch = decomp_batch.cuda()
    from eval.metrics import compute_lpips_batch
    lpips_val = float(compute_lpips_batch(orig_batch, decomp_batch, net))
    print(f"LPIPS: {lpips_val:.4f}")
except Exception as e:
    print(f"LPIPS: skipped ({e})")

# FID (simplified)
fid = -1.0
try:
    from eval.metrics import compute_fid_patches
    fid = float(compute_fid_patches(orig_batch.cpu(), decomp_batch.cpu(), 64))
    print(f"FID (simplified): {fid:.3f}")
except Exception as e:
    print(f"FID: error ({e})")

scores = {
    "experiments": {
        "kodak24_compression": {
            "results": {
                f"DDCM_K{K}_T{T}": {
                    "type": "proposed",
                    "K": K, "T": T, "M": M, "C": C,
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
PYEOF

echo "=== Done ==="
echo "Date: $(date)"
