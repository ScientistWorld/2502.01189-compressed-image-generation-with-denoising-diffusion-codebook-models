#!/bin/bash
# Quick container test job - verify the container has all needed dependencies
set -e

cd /home/user

echo "=== Container Test ==="
echo "Date: $(date)"

# Test 1: Python and PyTorch
echo "--- Python/PyTorch ---"
python3 --version
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# Test 2: Key packages
echo "--- Key packages ---"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import transformers; print(f'transformers: {transformers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import timm; print(f'timm: ok')"

# Test 3: SD model loading
echo "--- Model loading ---"
HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HOME=$HF_HOME

python3 -c "
import torch
from diffusers import StableDiffusionPipeline
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')
pipe = StableDiffusionPipeline.from_pretrained(
    'Manojb/stable-diffusion-2-1-base',
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    safety_checker=None,
    requires_safety_checker=False,
)
pipe = pipe.to(device)
print(f'Model loaded on {pipe.device}')
print(f'UNET type: {type(pipe.unet).__name__}')
del pipe
torch.cuda.empty_cache()
"

# Test 4: Kodak24 dataset
echo "--- Dataset ---"
KODAK_DIR="/home/user/data/shared/datasets/kodak24"
NUM=$(find "$KODAK_DIR" -name "*.png" 2>/dev/null | wc -l)
echo "Kodak24 images: $NUM"

# Test 5: Run DDCM compression (the actual job)
echo "=== Running DDCM Compression ==="
mkdir -p /home/user/data/compressed

MODEL_ID="Manojb/stable-diffusion-2-1-base"
K=8192
T=1000
M=1
C=1

OUTPUT_DIR="/home/user/data/compressed/kodak24_K${K}_T${T}"
mkdir -p "$OUTPUT_DIR"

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
    --gpu 0

echo "Compressed: $(find "$OUTPUT_DIR" -name '*_comp.png' | wc -l) images"

# Decompress
python3 latent_compression.py decompress \
    --input_dir "$OUTPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --float16 \
    --gpu 0

echo "Decompressed: $(find "$OUTPUT_DIR" -name '*_decomp.png' | wc -l) images"

# Evaluate
echo "=== Evaluating Results ==="
cd /home/user
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from eval.metrics import load_images_from_dir, compute_psnr_batch, compute_lpips_batch, compute_fid_patches, write_scores_json
import torch, os, json
import numpy as np

KODAK_DIR = '$KODAK_DIR'
OUTPUT_DIR = '$OUTPUT_DIR'
K = $K; T = $T; M = $M

orig_data = load_images_from_dir(KODAK_DIR)
decomp_data = load_images_from_dir(OUTPUT_DIR)
orig_dict = {os.path.basename(p): t for p, t in orig_data}
decomp_dict = {os.path.basename(p): t for p, t in decomp_data}
matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f'Matched images: {len(matched)}')

orig_batch = torch.stack([orig_dict[k] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

psnr = compute_psnr_batch(orig_batch, decomp_batch)
fid = compute_fid_patches(orig_batch, decomp_batch, 64)

lpips_val = -1.0
try:
    import lpips
    net = lpips.LPIPS(net='alex').eval()
    lpips_val = float(compute_lpips_batch(orig_batch, decomp_batch, net))
except:
    pass

# BPP for 64x64 patches
bpp = (T - 1) * np.ceil(np.log2(K)) / (64 * 64)

print(f'BPP: {bpp:.6f}')
print(f'FID: {fid:.3f}')
print(f'PSNR: {psnr:.3f}')
if lpips_val >= 0:
    print(f'LPIPS: {lpips_val:.4f}')

scores = {
    'experiments': {
        'kodak24_compression': {
            'results': {
                'DDCM_reproduced': {
                    'type': 'proposed',
                    'bpp': round(float(bpp), 6),
                    'fid': round(float(fid), 3),
                    'psnr': round(float(psnr), 3),
                    'lpips': round(lpips_val, 4) if lpips_val >= 0 else None,
                }
            }
        }
    }
}

os.makedirs('/home/user/scoring', exist_ok=True)
write_scores_json(scores, '/home/user/scoring/scores.json')
print('Scores written to /home/user/scoring/scores.json')
"

echo "=== Job Complete ==="
echo "Date: $(date)"
