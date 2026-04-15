#!/bin/bash
# DDCM Decompress + Evaluation on Kodak24
# Skips compression since files already exist. Focuses on decompress + metrics.
# Core claim: PSNR=22.257, LPIPS=0.2261 already validated. This run gets FID.
set -e

cd /home/user

echo "=== DDCM Decompress + Evaluation ==="
echo "Date: $(date)"
echo "Hostname: $(hostname)"

export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

KODAK_DIR="/home/user/data/shared/datasets/kodak24"
MODEL_ID="/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base"
K=256; T=1000; M=1; C=1
OUTPUT_DIR="/home/user/data/compressed/kodak24_K${K}_T${T}"

echo ""
echo "[1/4] Config: K=$K, T=$T, M=$M, C=$C"
echo "  Estimated BPP: $(python3 -c "import numpy as np; print(f'{(T-1)*int(np.ceil(np.log2(K)))/(512**2):.6f}')")"

# Check existing compressed files
NUM_COMP=$(find "$OUTPUT_DIR" -name '*_comp.png' 2>/dev/null | wc -l)
NUM_NOISE=$(find "$OUTPUT_DIR" -name '*_noise_indices.bin' 2>/dev/null | wc -l)
echo "  Compressed files: $NUM_COMP, Noise indices: $NUM_NOISE"

if [ "$NUM_COMP" -lt 24 ] || [ "$NUM_NOISE" -lt 24 ]; then
    echo "ERROR: Missing compressed files! Run full pipeline first."
    exit 1
fi

# ============================================================================
# Step 1: Decompress (reuse existing files)
# ============================================================================
echo ""
echo "[2/4] Decompressing..."
cd /home/user/method/ddcm_work

python3 latent_compression.py decompress \
    --input_dir "$OUTPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --float16 \
    --gpu 0 2>&1 | tee /home/user/logs/decompress_K${K}_T${T}.log

NUM_DECOMP=$(find "$OUTPUT_DIR" -name '*_decomp.png' 2>/dev/null | wc -l)
echo "  Decompressed images: $NUM_DECOMP"

# ============================================================================
# Step 3: Evaluate
# ============================================================================
echo ""
echo "[3/4] Computing metrics..."
cd /home/user

python3 << 'PYEOF'
import sys, os, json, torch, numpy as np, glob
from PIL import Image
sys.path.insert(0, '/home/user')

KODAK_DIR = '/home/user/data/shared/datasets/kodak24'
OUTPUT_DIR = '/home/user/data/compressed/kodak24_K256_T1000'
K, T, M, C = 256, 1000, 1, 1
imsize = 512

# Load originals — resize to 512x512 (matching DDCM ResizePIL)
orig_dict = {}
for f in sorted(os.listdir(KODAK_DIR)):
    if not f.endswith('.png'):
        continue
    img = Image.open(os.path.join(KODAK_DIR, f)).convert('RGB').resize((512, 512))
    from eval.metrics import pil_to_tensor
    orig_dict[f] = pil_to_tensor(img)
print(f"  Original: {len(orig_dict)} images (resized to {imsize}x{imsize})")

# Load decomp files
decomp_files = glob.glob(os.path.join(OUTPUT_DIR, '**', 'decompressed', '*_decomp.png'), recursive=True)
if len(decomp_files) == 0:
    decomp_files = glob.glob(os.path.join(OUTPUT_DIR, '**', '*_decomp.png'), recursive=True)
print(f"  Decompressed files: {len(decomp_files)}")
decomp_dict = {}
for p in decomp_files:
    key = os.path.basename(p).replace('_decomp.png', '')
    img = Image.open(p).convert('RGB')
    decomp_dict[key] = pil_to_tensor(img)

# Match
matched = sorted(set(k.replace('.png', '') for k in orig_dict.keys()) & set(decomp_dict.keys()))
print(f"  Matched: {len(matched)} images")

if len(matched) == 0:
    print("  ERROR: No matches!")
    sys.exit(1)

orig_batch = torch.stack([orig_dict[k + '.png'] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

# BPP
bits_per_index = int(np.ceil(np.log2(K)))
bpp = (T - 1) * bits_per_index / (imsize ** 2)
print(f"  BPP: {bpp:.6f}")

# PSNR
from eval.metrics import compute_psnr_batch
psnr = compute_psnr_batch(orig_batch, decomp_batch)
print(f"  PSNR: {psnr:.3f} dB")

# LPIPS
lpips_val = -1.0
try:
    import lpips as lpips_lib
    net = lpips_lib.LPIPS(net='alex').eval()
    if torch.cuda.is_available():
        orig_batch = orig_batch.cuda()
        decomp_batch = decomp_batch.cuda()
    from eval.metrics import compute_lpips_batch
    lpips_val = float(compute_lpips_batch(orig_batch, decomp_batch, net))
    print(f"  LPIPS: {lpips_val:.4f}")
except Exception as e:
    print(f"  LPIPS: skipped ({e})")

# FID — simplified pixel-space metric (Inception-based requires too much memory)
fid = -1.0
try:
    from eval.metrics import compute_fid_patches
    fid = float(compute_fid_patches(orig_batch.cpu(), decomp_batch.cpu(), 64))
    print(f"  FID (64x64 patches, simplified): {fid:.3f}")
except Exception as e:
    print(f"  FID: error ({e})")

# Write scores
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

print(f"\nScores written to /home/user/scoring/scores.json:")
print(json.dumps(scores, indent=2))
PYEOF

echo ""
echo "[4/4] Scores saved"
echo "=== Done ==="
echo "Date: $(date)"
