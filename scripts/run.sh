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
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# Test 2: Key packages
echo "--- Key packages ---"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import transformers; print(f'transformers: {transformers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import timm; print('timm: ok')"
python3 -c "import torch_fidelity; print('torch_fidelity: ok')"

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

# Test 5: Model loading (quick check with half the timesteps)
echo "--- Model loading (quick) ---"
python3 -c "
import sys, torch
sys.path.insert(0, '/home/user/method/ddcm-repo')
from ddcm.latent_models import load_model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Loading SD 2.1 on {device}...')
model, imsize = load_model('Manojb/stable-diffusion-2-1-base', 10, device, float16=True)
print(f'Model loaded! Image size: {imsize}')
print(f'Timesteps: {len(model.timesteps)}')
del model
torch.cuda.empty_cache()
"

# ============================================================================
# RUN DDCM COMPRESSION
# ============================================================================
echo "=== Running DDCM Compression on Kodak24 ==="
mkdir -p /home/user/data/compressed

MODEL_ID="Manojb/stable-diffusion-2-1-base"
K=8192
T=1000
M=1
C=1
PATCH_SIZE=64  # For FID computation

# Configuration description
# K=8192: 8192 noise candidates per timestep
# T=1000: 1000 diffusion timesteps
# M=1: No matching pursuit refinement
# Expected BPP: (T-1) * log2(K) / 512^2 = 999 * 13 / 262144 ≈ 0.0495
# Paper reports 0.030 for this configuration (possible image size difference)

OUTPUT_DIR="/home/user/data/compressed/kodak24_K${K}_T${T}"
mkdir -p "$OUTPUT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Parameters: K=$K, T=$T, M=$M, C=$C"

cd /home/user/method/ddcm-repo

# Run compression
echo "=== Compression Step ==="
python3 latent_compression.py compress \
    --input_dir "$KODAK_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_id "$MODEL_ID" \
    --K "$K" \
    --T "$T" \
    --M "$M" \
    --C "$C" \
    --float16 \
    --gpu 0 2>&1 | tee /home/user/logs/compression.log

# Count compressed images
NUM_COMP=$(find "$OUTPUT_DIR" -name '*_comp.png' 2>/dev/null | wc -l)
echo "Compressed images: $NUM_COMP"

# Run decompression
echo "=== Decompression Step ==="
cd /home/user/method/ddcm-repo
python3 latent_compression.py decompress \
    --input_dir "$OUTPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --float16 \
    --gpu 0 2>&1 | tee -a /home/user/logs/compression.log

NUM_DECOMP=$(find "$OUTPUT_DIR" -name '*_decomp.png' 2>/dev/null | wc -l)
echo "Decompressed images: $NUM_DECOMP"

# ============================================================================
# EVALUATE RESULTS
# ============================================================================
echo "=== Evaluating Results ==="
cd /home/user
python3 -c "
import sys, os, json, torch, numpy as np
sys.path.insert(0, '/home/user')

from eval.metrics import (
    load_images_from_dir, compute_psnr_batch, compute_lpips_batch,
    compute_fid_patches, write_scores_json
)

KODAK_DIR = '$KODAK_DIR'
OUTPUT_DIR = '$OUTPUT_DIR'
K = $K; T = $T; M = $M; PATCH = $PATCH_SIZE

# Compute theoretical BPP
imsize = 512
bits_per_index = int(np.ceil(np.log2(K)))
optimized_T = T - 1  # All timesteps except t=0
bpp = optimized_T * bits_per_index / (imsize ** 2)
print(f'BPP: {bpp:.6f}')

# Load original images
orig_data = load_images_from_dir(KODAK_DIR)
print(f'Original images loaded: {len(orig_data)}')

# Load decompressed images
decomp_data = load_images_from_dir(OUTPUT_DIR, pattern='*_decomp.png')
print(f'Decompressed images loaded: {len(decomp_data)}')

# Match by basename
orig_dict = {os.path.basename(p): t for p, t in orig_data}
decomp_dict = {os.path.basename(p.replace('_decomp', '_comp')): t for p, t in decomp_data}

matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f'Matched image pairs: {len(matched)}')

if len(matched) == 0:
    # Fallback: match by number
    matched_orig = sorted([p for p, t in orig_data], key=lambda x: os.path.basename(x))
    matched_decomp = sorted([p for p, t in decomp_data], key=lambda x: os.path.basename(x))
    n = min(len(matched_orig), len(matched_decomp))
    matched = list(zip(matched_orig[:n], matched_decomp[:n]))
    print(f'Fallback matching: {n} pairs')

if len(matched) > 0:
    if isinstance(matched[0], tuple):
        orig_batch = torch.stack([orig_dict[os.path.basename(p)] for p, _ in matched])
        decomp_batch = torch.stack([decomp_dict[os.path.basename(p.replace('_decomp.png', '_comp.png'))] for _, p in matched])
    else:
        orig_batch = torch.stack([orig_dict[k] for k in matched])
        decomp_batch = torch.stack([decomp_dict[k] for k in matched])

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

    # FID on patches
    try:
        fid = compute_fid_patches(orig_batch, decomp_batch, PATCH)
        print(f'FID (patch-based): {fid:.3f}')
    except Exception as e:
        print(f'FID error: {e}')
        fid = -1.0
else:
    print('ERROR: No matching images found!')
    psnr = -1.0; lpips_val = -1.0; fid = -1.0

# Write scores
scores = {
    'experiments': {
        'kodak24_compression': {
            'description': 'Image compression on Kodak24 512x512 using DDCM with SD 2.1',
            'weight': 0.35,
            'primary_metric': 'fid',
            'metrics': {
                'bpp': {'higher_is_better': False, 'coefficient': -0.3},
                'fid': {'higher_is_better': False, 'coefficient': 1.0},
                'psnr': {'higher_is_better': True, 'coefficient': 0.5},
                'lpips': {'higher_is_better': False, 'coefficient': -0.5}
            },
            'results': {
                'DDCM_reproduced': {
                    'type': 'proposed',
                    'bpp': round(float(bpp), 6),
                    'fid': round(float(fid), 3) if fid >= 0 else None,
                    'psnr': round(float(psnr), 3) if psnr >= 0 else None,
                    'lpips': round(float(lpips_val), 4) if lpips_val >= 0 else None,
                }
            }
        }
    }
}

os.makedirs('/home/user/scoring', exist_ok=True)
write_scores_json(scores, '/home/user/scoring/scores.json')
print('Scores written to /home/user/scoring/scores.json')
print(json.dumps(scores, indent=2))
"

echo "=== Job Complete ==="
echo "Date: $(date)"
