#!/bin/bash
# DDCM Compression + Decompression + Evaluation on Kodak24
# Core claim validation: DDCM compresses images using codebook-based noise selection.
# Target: Kodak24 512x512, K=256, T=1000, M=1 → BPP ~0.030
set -e

cd /home/user

echo "=== DDCM Reproduction Job ==="
echo "Date: $(date)"
echo "Hostname: $(hostname)"

# Environment setup for offline mode (compute nodes have no internet)
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

KODAK_DIR="/home/user/data/shared/datasets/kodak24"
# Use hub cache path (contains blobs/refs/snapshots structure for from_pretrained)
MODEL_ID="/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base"

echo ""
echo "[1/6] Verifying prerequisites..."
NUM_KODAK=$(find "$KODAK_DIR" -maxdepth 1 -name "*.png" 2>/dev/null | wc -l)
echo "  Kodak24 images: $NUM_KODAK"

MODEL_DIR="$HF_HOME/models--Manojb--stable-diffusion-2-1-base"
if [ -d "$MODEL_DIR" ]; then
    echo "  SD 2.1 model: found ($(du -sh $MODEL_DIR 2>/dev/null | cut -f1))"
else
    echo "WARNING: SD 2.1 model not found at $MODEL_DIR"
fi

# ============================================================================
# Configuration: K=256, T=1000, M=1, C=1
# Kodak24 512x512, BPP ≈ 0.030 (matches paper's lowest BPP entry in Table 3)
# ============================================================================
K=256
T=1000
M=1
C=1
OUTPUT_DIR="/home/user/data/compressed/kodak24_K${K}_T${T}"
mkdir -p "$OUTPUT_DIR"
mkdir -p /home/user/logs

echo ""
echo "[2/6] Config: K=$K, T=$T, M=$M, C=$C"
python3 -c "
import numpy as np
K=$K; T=$T; imsize=512
bits_per_index = int(np.ceil(np.log2(K)))
bpp = (T - 1) * bits_per_index / (imsize ** 2)
print(f'  Estimated BPP: {bpp:.6f}')
"

# ============================================================================
# Step 1: Compress Kodak24 images
# The model loading in latent_models.py auto-converts pickle-zip weights
# to safetensors if safetensors is installed.
# ============================================================================
echo ""
echo "[3/6] Compressing Kodak24 images..."
cd /home/user/method/ddcm_work

python3 latent_compression.py compress \
    --input_dir "$KODAK_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_id "$MODEL_ID" \
    -K "$K" \
    -T "$T" \
    -M "$M" \
    -C "$C" \
    --float16 \
    --gpu 0 2>&1 | tee /home/user/logs/compress_K${K}_T${T}.log

NUM_COMP=$(find "$OUTPUT_DIR" -name '*_comp.png' 2>/dev/null | wc -l)
echo "  Compressed images: $NUM_COMP"

if [ "$NUM_COMP" -lt 1 ]; then
    echo "ERROR: Compression produced no images!"
    exit 1
fi

# ============================================================================
# Step 2: Decompress
# ============================================================================
echo ""
echo "[4/6] Decompressing..."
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
echo "[5/6] Computing metrics..."
cd /home/user

python3 << 'PYEOF'
import sys, os, json, torch, numpy as np, glob
from PIL import Image
sys.path.insert(0, '/home/user')

from eval.metrics import (
    load_images_from_dir, compute_psnr_batch, compute_lpips_batch,
    compute_fid_patches, pil_to_tensor
)

KODAK_DIR = '/home/user/data/shared/datasets/kodak24'
OUTPUT_DIR = '/home/user/data/compressed/kodak24_K256_T1000'
K, T, M, C = 256, 1000, 1, 1

# Load original images — resize to 512x512 to match DDCM preprocessing (ResizePIL)
# The paper says "center crop and resize to 512x512" but the code uses simple resize
print(f"  Loading originals from {KODAK_DIR}")
orig_dict = {}
for f in sorted(os.listdir(KODAK_DIR)):
    if not f.endswith('.png'):
        continue
    img = Image.open(os.path.join(KODAK_DIR, f)).convert('RGB')
    img = img.resize((512, 512))
    orig_dict[f] = pil_to_tensor(img)
print(f"  Original: {len(orig_dict)} images (resized to 512x512)")

# Load decompressed images (check decompressed/ subdir first, then root level)
decomp_files = glob.glob(os.path.join(OUTPUT_DIR, '**', 'decompressed', '*_decomp.png'), recursive=True)
if len(decomp_files) == 0:
    decomp_files = glob.glob(os.path.join(OUTPUT_DIR, '**', '*_decomp.png'), recursive=True)
print(f"  Decompressed files: {len(decomp_files)}")
decomp_dict = {}
for p in decomp_files:
    basename = os.path.basename(p)
    key = basename.replace('_decomp.png', '')
    img = Image.open(p).convert('RGB')
    decomp_dict[key] = pil_to_tensor(img)

# Match by base name (strip .png from originals so they match decomp keys like 'kodim01')
matched = sorted(set(k.replace('.png', '') for k in orig_dict.keys()) & set(decomp_dict.keys()))
print(f"  Matched: {len(matched)} images")

if len(matched) == 0:
    print("  No matches found!")
    print(f"    Original keys: {sorted(orig_dict.keys())[:5]}")
    print(f"    Decompressed keys: {sorted(decomp_dict.keys())[:5]}")
    sys.exit(1)

orig_batch = torch.stack([orig_dict[k + '.png'] for k in matched])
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
    print(f"  LPIPS: skipped ({e})")

# FID — try proper Inception-based first, fall back to simplified
fid = -1.0
try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    fid_metric = FrechetInceptionDistance(feature=2048)
    orig_uint8 = ((orig_batch + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
    decomp_uint8 = ((decomp_batch + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
    # Patch-based FID (64x64 patches as per paper protocol for Kodak24)
    for i in range(len(matched)):
        patches_r, patches_f = [], []
        for r in range(0, imsize-64+1, 64):
            for c in range(0, imsize-64+1, 64):
                patches_r.append(orig_uint8[i:i+1, :, r:r+64, c:c+64])
                patches_f.append(decomp_uint8[i:i+1, :, r:r+64, c:c+64])
        fid_metric.update(torch.cat(patches_r), real=True)
        fid_metric.update(torch.cat(patches_f), real=False)
    fid = float(fid_metric.compute())
    print(f"  FID (64x64 patches, Inception): {fid:.3f}")
except Exception as e:
    print(f"  Inception FID failed ({e}), trying simplified...")
    try:
        fid = float(compute_fid_patches(orig_batch, decomp_batch, 64))
        print(f"  FID (64x64 patches, simplified): {fid:.3f}")
    except Exception as e2:
        print(f"  FID: error ({e2})")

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

print("\nScores written:")
print(json.dumps(scores, indent=2))
PYEOF

echo ""
echo "[6/6] Scores saved to /home/user/scoring/scores.json"
echo "=== Done ==="
echo "Date: $(date)"
