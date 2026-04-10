#!/bin/bash
# DDCM compression/reproduction job
set -e

cd /home/user

echo "=== Container Test ==="
echo "Date: $(date)"

# Set up environment
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/shared/hf_cache
export PYTHONUNBUFFERED=1

# Test 1: Python and PyTorch
echo "--- Python/PyTorch ---"
python3 --version
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')" 2>/dev/null || echo "PyTorch not available in this test"

# Test 2: Key packages
echo "--- Key packages ---"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import transformers; print(f'transformers: {transformers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import timm; print('timm: ok')"
python3 -c "import torch_fidelity; print('torch_fidelity: ok')" 2>/dev/null || echo "torch_fidelity not found (optional)"

# Test 3: DDCM code imports
echo "--- DDCM imports ---"
python3 -c "
import sys
sys.path.insert(0, '/home/user/method/ddcm-repo')
from ddcm.latent_models import load_model
from ddcm.latent_runners import compress
print('DDCM imports: ok')
"

# Test 4: Kodak24 dataset
echo "--- Dataset ---"
KODAK_DIR="/home/user/data/shared/datasets/kodak24"
NUM=$(find "$KODAK_DIR" -name "*.png" -size +1k 2>/dev/null | wc -l)
echo "Kodak24 images (non-empty): $NUM"
if [ "$NUM" -lt 20 ]; then
    echo "ERROR: Kodak24 dataset incomplete or corrupted!"
    ls -la "$KODAK_DIR"/*.png | head -5
    exit 1
fi

# ============================================================================
# CONFIGURE EXPERIMENTS
# ============================================================================
# We run multiple BPP levels to match paper Table 3 (Kodak24)
# K values from paper: 8192 (lowest BPP ~0.030), higher K = higher BPP
# T = 1000 for all, M = 1 (standard compression)

MODEL_ID="Manojb/stable-diffusion-2-1-base"
PATCH_SIZE=64  # For FID computation on Kodak patches

declare -A CONFIGS
# Format: K=T=BPP
# The paper's Table 3 for Kodak24 uses K ∈ {256, 1024, 8192} with T=1000
# K=256 → (999 * 8) / 262144 = 0.0305 BPP
# K=1024 → (999 * 10) / 262144 = 0.0381 BPP
# K=8192 → (999 * 13) / 262144 = 0.0496 BPP
CONFIGS["K256_T1000"]="256 1000 1 1"
CONFIGS["K1024_T1000"]="1024 1000 1 1"
CONFIGS["K8192_T1000"]="8192 1000 1 1"

# ============================================================================
# RUN ALL CONFIGS AND COLLECT SCORES
# ============================================================================
all_scores='{"experiments": {}}'

for config_name in "${!CONFIGS[@]}"; do
    read -r K T M C <<< "${CONFIGS[$config_name]}"
    echo ""
    echo "============================================"
    echo "Running: $config_name (K=$K, T=$T, M=$M, C=$C)"
    echo "============================================"

    OUTPUT_DIR="/home/user/data/compressed/kodak24_${config_name}"
    mkdir -p "$OUTPUT_DIR"

    # ---- COMPRESS ----
    echo "=== Compression ==="
    cd /home/user/method/ddcm-repo
    python3 latent_compression.py compress \
        --input_dir "$KODAK_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --model_id "$MODEL_ID" \
        --K "$K" \
        --T "$T" \
        --M "$M" \
        --C "$C" \
        --float16 \
        --gpu 0 2>&1 | tee /home/user/logs/compression_${config_name}.log

    NUM_COMP=$(find "$OUTPUT_DIR" -name '*_comp.png' 2>/dev/null | wc -l)
    echo "Compressed images: $NUM_COMP"

    # ---- DECOMPRESS ----
    echo "=== Decompression ==="
    cd /home/user/method/ddcm-repo
    python3 latent_compression.py decompress \
        --input_dir "$OUTPUT_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --float16 \
        --gpu 0 2>&1 | tee -a /home/user/logs/compression_${config_name}.log

    NUM_DECOMP=$(find "$OUTPUT_DIR" -name '*_decomp.png' 2>/dev/null | wc -l)
    echo "Decompressed images: $NUM_DECOMP"

    # ---- EVALUATE ----
    echo "=== Evaluation ==="
    cd /home/user
    SCORE=$(python3 -c "
import sys, os, json, torch, numpy as np
sys.path.insert(0, '/home/user')

from eval.metrics import (
    load_images_from_dir, compute_psnr_batch, compute_lpips_batch,
    compute_fid_patches
)

KODAK_DIR = '$KODAK_DIR'
OUTPUT_DIR = '$OUTPUT_DIR'
K = $K; T = $T

# Compute BPP
imsize = 512
bits_per_index = int(np.ceil(np.log2(K)))
optimized_T = T - 1
bpp = optimized_T * bits_per_index / (imsize ** 2)
print(f'Config: K={K}, T={T}, BPP={bpp:.6f}')

# Load images
orig_data = load_images_from_dir(KODAK_DIR)
decomp_data = load_images_from_dir(OUTPUT_DIR, pattern='*_decomp.png')
print(f'Original: {len(orig_data)}, Decompressed: {len(decomp_data)}')

# Match by basename
orig_dict = {os.path.basename(p): t for p, t in orig_data}
decomp_dict = {os.path.basename(p.replace('_decomp.png','.png').replace('_comp.png','.png')): t for p, t in decomp_data}

# Try exact match first
matched_keys = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
if len(matched_keys) == 0:
    # Fallback: match by number
    matched_keys = sorted(orig_dict.keys())[:len(decomp_data)]
    decomp_dict = {os.path.basename(p): t for p, t in decomp_data}

matched_keys = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
if len(matched_keys) == 0:
    print('ERROR: no matching images')
    print(f'Orig keys: {list(orig_dict.keys())[:5]}')
    print(f'Decomp keys: {list(decomp_dict.keys())[:5]}')
    exit(1)

orig_batch = torch.stack([orig_dict[k] for k in matched_keys])
decomp_batch = torch.stack([decomp_dict[k] for k in matched_keys])

# PSNR
psnr = compute_psnr_batch(orig_batch, decomp_batch)
print(f'PSNR: {psnr:.3f}')

# LPIPS
lpips_val = -1.0
try:
    import lpips as lpips_lib
    net = lpips_lib.LPIPS(net='alex').eval().cuda()
    lpips_val = float(compute_lpips_batch(orig_batch.cuda(), decomp_batch.cuda(), net))
    print(f'LPIPS: {lpips_val:.4f}')
except Exception as e:
    print(f'LPIPS error: {e}')

# FID
fid = -1.0
try:
    fid = compute_fid_patches(orig_batch, decomp_batch, 64)
    print(f'FID: {fid:.3f}')
except Exception as e:
    print(f'FID error: {e}')

# Output as JSON for collection
result = {
    'bpp': round(float(bpp), 6),
    'psnr': round(float(psnr), 3),
    'lpips': round(float(lpips_val), 4) if lpips_val >= 0 else None,
    'fid': round(float(fid), 3) if fid >= 0 else None
}
print(json.dumps(result))
" 2>&1)

    echo "Score result: $SCORE"

    # Append to all_scores
    all_scores=$(python3 -c "
import json
scores = json.loads('$all_scores')
result = json.loads('$SCORE')
config_name = '$config_name'
k = int('$K')

# Create experiment name based on BPP
bpp = result['bpp']
exp_name = 'kodak24_K' + str(k)
if 'kodak24_compression' not in scores['experiments']:
    scores['experiments']['kodak24_compression'] = {
        'description': 'Image compression on Kodak24 512x512 using DDCM with SD 2.1',
        'weight': 0.35,
        'primary_metric': 'fid',
        'metrics': {
            'bpp': {'higher_is_better': False, 'coefficient': -0.3},
            'fid': {'higher_is_better': False, 'coefficient': 1.0},
            'psnr': {'higher_is_better': True, 'coefficient': 0.5},
            'lpips': {'higher_is_better': False, 'coefficient': -0.5}
        },
        'results': {}
    }
scores['experiments']['kodak24_compression']['results']['DDCM_K' + str(k)] = {
    'type': 'proposed',
    'bpp': result['bpp'],
    'fid': result.get('fid'),
    'psnr': result.get('psnr'),
    'lpips': result.get('lpips')
}
print(json.dumps(scores))
")
    echo "Updated scores JSON"

    # Clean up GPU memory between configs
    python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    sleep 2

done

# ============================================================================
# WRITE FINAL SCORES
# ============================================================================
echo ""
echo "=== Writing Final Scores ==="
echo "$all_scores" | python3 -c "
import sys, json
scores = json.load(sys.stdin)
os.makedirs('/home/user/scoring', exist_ok=True)
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Scores written to /home/user/scoring/scores.json')
print(json.dumps(scores, indent=2))
"

echo "=== Job Complete ==="
echo "Date: $(date)"
