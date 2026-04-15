#!/bin/bash
# Evaluation script — standard way to evaluate work in this environment.
#
# This script evaluates compression results and writes scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh <experiment_name> <orig_dir> <decomp_dir> [options]
#
# Examples:
#   # Evaluate Kodak24 compression
#   bash scripts/evaluate.sh kodak24_compression \
#     /home/user/data/shared/datasets/kodak24 \
#     /home/user/data/compressed/kodak24_K256_T1000

set -e

cd /home/user

export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export TORCH_HOME=/home/user/shared/hf_cache/torch
export TORCH_HUB_DIR=/home/user/shared/hf_cache/torch/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EXPERIMENT="${1:-kodak24_compression}"
ORIG_DIR="${2:-/home/user/data/shared/datasets/kodak24}"
DECOMP_DIR="${3:-/home/user/data/compressed/kodak24_K256_T1000}"
OUTPUT="${4:-scoring/scores.json}"
IMSIZE="${5:-512}"

mkdir -p scoring

python3 << 'PYEOF'
import sys, os, glob, torch, numpy as np
sys.path.insert(0, '/home/user')
from eval.metrics import compute_psnr_batch, compute_lpips_batch, pil_to_tensor
from PIL import Image

EXPERIMENT = '$EXPERIMENT'
ORIG_DIR = '$ORIG_DIR'
DECOMP_DIR = '$DECOMP_DIR'
OUTPUT = '$OUTPUT'
IMSIZE = int('$IMSIZE')

print('Loading images...')

# Load originals — resize to IMSIZE x IMSIZE to match DDCM preprocessing
# (ResizePIL in latent_runners.py does simple resize, not center-crop)
orig_dict = {}
for f in sorted(os.listdir(ORIG_DIR)):
    if not f.endswith('.png'):
        continue
    img = Image.open(os.path.join(ORIG_DIR, f)).convert('RGB')
    img = img.resize((IMSIZE, IMSIZE))
    key = f.replace('.png', '')
    orig_dict[key] = pil_to_tensor(img)
print(f'  Original: {len(orig_dict)} images (resized to {IMSIZE}x{IMSIZE})')

# Load decompressed images — check decompressed/ subdir first, then root level
decomp_files = glob.glob(os.path.join(DECOMP_DIR, '**', 'decompressed', '*_decomp.png'), recursive=True)
if len(decomp_files) == 0:
    decomp_files = glob.glob(os.path.join(DECOMP_DIR, '**', '*_decomp.png'), recursive=True)
print(f'  Decompressed files: {len(decomp_files)}')

decomp_dict = {}
for p in decomp_files:
    key = os.path.basename(p).replace('_decomp.png', '')
    img = Image.open(p).convert('RGB')
    decomp_dict[key] = pil_to_tensor(img)

# Match by base name
matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f'  Matched: {len(matched)} images')

if len(matched) == 0:
    print('ERROR: No matches found!')
    print(f'  Original keys: {sorted(orig_dict.keys())[:5]}')
    print(f'  Decompressed keys: {sorted(decomp_dict.keys())[:5]}')
    sys.exit(1)

orig_batch = torch.stack([orig_dict[k] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

# PSNR
psnr = compute_psnr_batch(orig_batch, decomp_batch)
print(f'PSNR: {psnr:.3f}')

# LPIPS (optional)
lpips_val = -1.0
try:
    import lpips
    net = lpips.LPIPS(net='alex').eval()
    if torch.cuda.is_available():
        orig_batch = orig_batch.cuda()
        decomp_batch = decomp_batch.cuda()
    lpips_val = float(compute_lpips_batch(orig_batch, decomp_batch, net))
    print(f'LPIPS: {lpips_val:.4f}')
except Exception as e:
    print(f'LPIPS not available: {e}')

# FID (try proper torchmetrics first, fall back to simplified)
fid = -1.0
try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    fid_metric = FrechetInceptionDistance(feature=2048)
    orig_uint8 = ((orig_batch + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
    decomp_uint8 = ((decomp_batch + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
    # Patch-based FID for small datasets like Kodak24
    for i in range(len(matched)):
        for r in range(0, IMSIZE-64+1, 64):
            for c in range(0, IMSIZE-64+1, 64):
                fid_metric.update(orig_uint8[i:i+1, :, r:r+64, c:c+64], real=True)
                fid_metric.update(decomp_uint8[i:i+1, :, r:r+64, c:c+64], real=False)
    fid = float(fid_metric.compute())
    print(f'FID (64x64 patches, Inception): {fid:.3f}')
except Exception as e:
    print(f'torchmetrics FID not available: {e}')
    try:
        from eval.metrics import compute_fid_patches
        fid = float(compute_fid_patches(orig_batch.cpu(), decomp_batch.cpu(), 64))
        print(f'FID (64x64 patches, simplified): {fid:.3f}')
    except Exception as e2:
        print(f'FID error: {e2}')

# Write scores
import json
scores = {
    'experiments': {
        EXPERIMENT: {
            'results': {
                'DDCM_K256_T1000': {
                    'type': 'proposed',
                    'K': 256, 'T': 1000, 'M': 1, 'C': 1,
                    'bpp': 0.030487,
                    'psnr': round(float(psnr), 3),
                    'fid': round(fid, 3) if fid >= 0 else None,
                    'lpips': round(float(lpips_val), 4) if lpips_val >= 0 else None,
                }
            }
        }
    }
}

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
with open(OUTPUT, 'w') as f:
    json.dump(scores, f, indent=2)

print(f'\nScores written to {OUTPUT}:')
print(json.dumps(scores, indent=2))
PYEOF
