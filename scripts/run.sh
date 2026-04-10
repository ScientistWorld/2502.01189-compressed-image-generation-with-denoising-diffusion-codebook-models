#!/bin/bash
# DDCM Compression + Evaluation on Kodak24
# Reproduces the core claim: DDCM achieves competitive image compression on Kodak24
set -e

cd /home/user

echo "=== DDCM Reproduction Job ==="
echo "Date: $(date)"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Environment setup
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/shared/hf_cache
export PYTHONUNBUFFERED=1

# Verify prerequisites
echo ""
echo "[Setup] Verifying prerequisites..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python3 -c "import diffusers; print(f'diffusers: ok')"
python3 -c "import lpips; print(f'lpips: ok')"

# Verify Kodak24
KODAK_DIR="/home/user/data/shared/datasets/kodak24"
NUM_KODAK=$(find "$KODAK_DIR" -maxdepth 1 -name "*.png" 2>/dev/null | wc -l)
echo "Kodak24 images: $NUM_KODAK"
if [ "$NUM_KODAK" -lt 20 ]; then
    echo "ERROR: Kodak24 dataset incomplete!"
    exit 1
fi

# Verify SD model
SD_MODEL_DIR="$HF_HOME/models--Manojb--stable-diffusion-2-1-base"
if [ ! -d "$SD_MODEL_DIR" ]; then
    echo "ERROR: SD model not found at $SD_MODEL_DIR"
    exit 1
fi
echo "SD 2.1 model found"

# ============================================================================
# RUN CONFIGURATIONS
# Each config produces a specific BPP level matching paper Table 3
# BPP = (T-1) * ceil(log2(K)) / (512*512) for M=1, C=1
# K=256 -> BPP~0.030, K=1024->BPP~0.038, K=8192->BPP~0.050
# ============================================================================
MODEL_ID="Manojb/stable-diffusion-2-1-base"
T=1000
M=1
C=1

declare -a CONFIGS
CONFIGS=( "K256:256:1000" "K1024:1024:1000" "K8192:8192:1000" )

cd /home/user/method/ddcm-repo

for cfg in "${CONFIGS[@]}"; do
    IFS=':' read -r name K T <<< "$cfg"
    echo ""
    echo "============================================"
    echo "Config: $name (K=$K, T=$T)"
    echo "============================================"

    OUTPUT_DIR="/home/user/data/compressed/kodak24_${name}"
    mkdir -p "$OUTPUT_DIR"

    # ---- COMPRESS ----
    echo "[Compress] Starting..."
    python3 latent_compression.py compress \
        --input_dir "$KODAK_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --model_id "$MODEL_ID" \
        --K "$K" \
        --T "$T" \
        --M "$M" \
        --C "$C" \
        --float16 \
        --gpu 0 2>&1 | tail -20

    NUM_COMP=$(find "$OUTPUT_DIR" -name '*_comp.png' 2>/dev/null | wc -l)
    echo "Compressed images: $NUM_COMP"

    # ---- DECOMPRESS ----
    echo "[Decompress] Starting..."
    python3 latent_compression.py decompress \
        --input_dir "$OUTPUT_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --float16 \
        --gpu 0 2>&1 | tail -10

    NUM_DECOMP=$(find "$OUTPUT_DIR" -name '*_decomp.png' 2>/dev/null | wc -l)
    echo "Decompressed images: $NUM_DECOMP"

    # Free GPU memory
    python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    sleep 3
done

echo ""
echo "=== All compression/decompression done ==="
echo "Date: $(date)"

# ============================================================================
# EVALUATE ALL RESULTS
# ============================================================================
echo ""
echo "=== Evaluating Results ==="

cd /home/user
mkdir -p /home/user/scoring

python3 << 'PYEOF'
import sys, os, json, torch, numpy as np
sys.path.insert(0, '/home/user')

from eval.metrics import (
    load_images_from_dir, compute_psnr_batch, compute_lpips_batch,
    compute_fid_patches
)

KODAK_DIR = '/home/user/data/shared/datasets/kodak24'

all_results = {}

configs = [
    ("K256", 256, 1000),
    ("K1024", 1024, 1000),
    ("K8192", 8192, 1000),
]

# Load original images
orig_data = load_images_from_dir(KODAK_DIR)
orig_dict = {os.path.basename(p): t for p, t in orig_data}
print(f"Loaded {len(orig_dict)} original images from Kodak24")

for name, K, T in configs:
    print(f"\n--- Evaluating K={K} ---")
    output_dir = f"/home/user/data/compressed/kodak24_{name}"

    # Load decompressed images
    decomp_data = load_images_from_dir(output_dir, pattern='*_decomp.png')
    decomp_dict = {os.path.basename(p).replace('_decomp.png', '.png'): t
                   for p, t in decomp_data}

    # Match images
    matched_keys = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
    print(f"  Matched: {len(matched_keys)} images")

    if len(matched_keys) == 0:
        print(f"  WARNING: No matching images for K={K}!")
        # Debug: print first few keys
        print(f"  Orig keys (first 3): {list(orig_dict.keys())[:3]}")
        print(f"  Decomp keys (first 3): {list(decomp_dict.keys())[:3]}")
        continue

    orig_batch = torch.stack([orig_dict[k] for k in matched_keys])
    decomp_batch = torch.stack([decomp_dict[k] for k in matched_keys])

    # Compute BPP
    imsize = 512
    bits_per_index = int(np.ceil(np.log2(K)))
    optimized_T = T - 1
    bpp = optimized_T * bits_per_index / (imsize ** 2)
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
        print(f"  LPIPS error: {e}")

    # FID (patch-based, 64x64 for Kodak)
    fid = -1.0
    try:
        fid = float(compute_fid_patches(orig_batch, decomp_batch, 64))
        print(f"  FID (64x64): {fid:.3f}")
    except Exception as e:
        print(f"  FID error: {e}")

    all_results[f'DDCM_{name}'] = {
        'type': 'proposed',
        'K': K,
        'T': T,
        'bpp': round(float(bpp), 6),
        'psnr': round(float(psnr), 3),
        'lpips': round(float(lpips_val), 4) if lpips_val >= 0 else None,
        'fid': round(float(fid), 3) if fid >= 0 else None
    }

    # Free memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
            "results": all_results
        }
    }
}

os.makedirs('/home/user/scoring', exist_ok=True)
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

print("\n=== Scores written to /home/user/scoring/scores.json ===")
print(json.dumps(scores, indent=2))

PYEOF

echo ""
echo "=== Job Complete ==="
echo "Date: $(date)"
