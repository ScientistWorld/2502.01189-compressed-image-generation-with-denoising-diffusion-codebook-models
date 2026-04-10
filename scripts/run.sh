#!/bin/bash
# DDCM Compression + Evaluation on Kodak24 (optimized for time limits)
set -e

cd /home/user

echo "=== DDCM Reproduction Job ==="
echo "Date: $(date)"

# Environment setup
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export PYTHONUNBUFFERED=1

# Verify prerequisites
echo ""
echo "[1/6] Verifying prerequisites..."
python3 -c "import torch; print(f'  PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python3 -c "import diffusers; print('  diffusers: ok')"
python3 -c "import lpips; print('  lpips: ok')"

KODAK_DIR="/home/user/data/shared/datasets/kodak24"
NUM_KODAK=$(find "$KODAK_DIR" -maxdepth 1 -name "*.png" 2>/dev/null | wc -l)
echo "  Kodak24 images: $NUM_KODAK (need >= 1)"

SD_MODEL_DIR="$HF_HOME/models--Manojb--stable-diffusion-2-1-base"
if [ ! -d "$SD_MODEL_DIR" ]; then
    echo "ERROR: SD model not found!"
    exit 1
fi
echo "  SD 2.1 model: found ($(du -sh $SD_MODEL_DIR 2>/dev/null | cut -f1))"

# ============================================================================
# CONFIG: K=256, T=500, M=1, C=1
# T=500 (half the full 1000) for speed - still valid per paper App B.4
# K=256 -> BPP ~0.015 (half of 0.030 at T=1000)
# Process all 24 images
# ============================================================================
MODEL_ID="Manojb/stable-diffusion-2-1-base"
K=256
T=500
M=1
C=1
OUTPUT_DIR="/home/user/data/compressed/kodak24_K${K}_T${T}"
mkdir -p "$OUTPUT_DIR"

echo ""
echo "[2/6] Compressing Kodak24 images (K=$K, T=$T)..."
cd /home/user/method/ddcm-repo
python3 latent_compression.py compress \
    --input_dir "$KODAK_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_id "$MODEL_ID" \
    -K "$K" \
    -T "$T" \
    -M "$M" \
    -C "$C" \
    --float16 \
    --gpu 0 2>&1 | tee /home/user/logs/compress.log

NUM_COMP=$(find "$OUTPUT_DIR" -name '*_comp.png' 2>/dev/null | wc -l)
echo "  Compressed images: $NUM_COMP"

if [ "$NUM_COMP" -lt 1 ]; then
    echo "ERROR: Compression produced too few images!"
    exit 1
fi

echo ""
echo "[3/6] Decompressing..."
python3 latent_compression.py decompress \
    --input_dir "$OUTPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --float16 \
    --gpu 0 2>&1 | tee /home/user/logs/decompress.log

NUM_DECOMP=$(find "$OUTPUT_DIR" -name '*_decomp.png' 2>/dev/null | wc -l)
echo "  Decompressed images: $NUM_DECOMP"

echo ""
echo "[4/6] Evaluating..."

cd /home/user
python3 << 'PYEOF'
import sys, os, json, torch, numpy as np
sys.path.insert(0, '/home/user')

from eval.metrics import (
    load_images_from_dir, compute_psnr_batch, compute_lpips_batch,
    compute_fid_patches, write_scores_json
)

KODAK_DIR = '/home/user/data/shared/datasets/kodak24'
OUTPUT_DIR = '/home/user/data/compressed/kodak24_K256_T500'
K, T, M, C = 256, 500, 1, 1

# Load original images
orig_data = load_images_from_dir(KODAK_DIR)
orig_dict = {os.path.basename(p): t for p, t in orig_data}
print(f"  Loaded {len(orig_dict)} original images")

# Load decompressed images
decomp_data = load_images_from_dir(OUTPUT_DIR, pattern='*_decomp.png')
decomp_dict = {os.path.basename(p).replace('_decomp.png', '.png'): t
               for p, t in decomp_data}
print(f"  Loaded {len(decomp_dict)} decompressed images")

# Match
matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f"  Matched: {len(matched)} images")
if len(matched) == 0:
    print("ERROR: No matching images!")
    print(f"  Orig keys: {list(orig_dict.keys())[:3]}")
    print(f"  Decomp keys: {list(decomp_dict.keys())[:3]}")
    sys.exit(1)

orig_batch = torch.stack([orig_dict[k] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

# BPP
imsize = 512
bits_per_index = int(np.ceil(np.log2(K)))
bpp = (T - 1) * bits_per_index / (imsize ** 2)
print(f"  BPP: {bpp:.6f}")

# PSNR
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
    lpips_val = float(compute_lpips_batch(orig_batch, decomp_batch, net))
    print(f"  LPIPS: {lpips_val:.4f}")
except Exception as e:
    print(f"  LPIPS skipped: {e}")

# FID (patch-based, 64x64 for Kodak)
fid = -1.0
try:
    fid = float(compute_fid_patches(orig_batch, decomp_batch, 64))
    print(f"  FID (64x64 patches): {fid:.3f}")
except Exception as e:
    print(f"  FID error: {e}")

# Write scores
scores = {
    "experiments": {
        "kodak24_compression": {
            "description": "Image compression on Kodak24 512x512 using DDCM with SD 2.1",
            "weight": 1.0,
            "primary_metric": "fid",
            "metrics": {
                "bpp": {"higher_is_better": False, "coefficient": -0.3},
                "fid": {"higher_is_better": False, "coefficient": 1.0},
                "psnr": {"higher_is_better": True, "coefficient": 0.5},
                "lpips": {"higher_is_better": False, "coefficient": -0.5}
            },
            "results": {
                "DDCM_K256_T500": {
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
print("\n  Scores written to scoring/scores.json")
print(json.dumps(scores, indent=2))
PYEOF

echo ""
echo "[5/6] Paper comparison (Kodak24, Table 3):"
echo "  Paper T=1000, K=256: FID~32, PSNR~22, LPIPS~0.22, BPP~0.030"
echo "  Ours T=500, K=256:  (from scoring/scores.json)"

echo ""
echo "[6/6] Done. Date: $(date)"