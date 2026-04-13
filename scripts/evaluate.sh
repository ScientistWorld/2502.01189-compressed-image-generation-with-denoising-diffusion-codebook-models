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
#     /home/user/data/kodak24/original \
#     /home/user/data/kodak24/compressed \
#     --patch_fid --patch_size 64 --K 8192 --T 1000 --M 1
#
#   # Evaluate CLIC2020 compression
#   bash scripts/evaluate.sh clic2020_compression \
#     /home/user/data/clic2020/original \
#     /home/user/data/clic2020/compressed \
#     --patch_fid --patch_size 128 --K 8192 --T 1000 --M 1

set -e

cd /home/user

EXPERIMENT="${1:-kodak24_compression}"
ORIG_DIR="${2:-}"
DECOMP_DIR="${3:-}"
OUTPUT="${4:-scoring/scores.json}"

mkdir -p scoring

if [ -z "$ORIG_DIR" ] || [ -z "$DECOMP_DIR" ]; then
    echo "Usage: bash scripts/evaluate.sh <experiment> <orig_dir> <decomp_dir> [output]"
    echo "Using defaults if not provided..."
    ORIG_DIR="/home/user/data/kodak24/original"
    DECOMP_DIR="/home/user/data/kodak24/decompressed"
fi

python3 -c "
import sys
sys.path.insert(0, '/home/user')
from eval.metrics import load_images_from_dir, compute_psnr_batch, compute_lpips_batch, compute_fid_patches, write_scores_json
import torch
import os

print('Loading images...')
orig_data = load_images_from_dir('$ORIG_DIR')
decomp_data = [(p, t) for p, t in load_images_from_dir('$DECOMP_DIR/decompressed') if '_decomp.png' in p]
print(f'  Original: {len(orig_data)}, Decompressed: {len(decomp_data)}')

orig_dict = {os.path.basename(p).replace('.png', ''): t for p, t in orig_data}
decomp_dict = {os.path.basename(p).replace('_decomp.png', ''): t for p, t in decomp_data}

matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f'  Matched: {len(matched)} images')

orig_batch = torch.stack([orig_dict[k] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

# PSNR
psnr = compute_psnr_batch(orig_batch, decomp_batch)
print(f'PSNR: {psnr:.3f}')

# FID (patch-based for Kodak)
fid = compute_fid_patches(orig_batch, decomp_batch, patch_size=64)
print(f'FID: {fid:.3f}')

# LPIPS (optional)
lpips_val = -1.0
try:
    import lpips
    net = lpips.LPIPS(net='alex').eval()
    lpips_val = compute_lpips_batch(orig_batch, decomp_batch, net)
    print(f'LPIPS: {lpips_val:.4f}')
except:
    print('LPIPS not available, skipping')

scores = {
    '$EXPERIMENT': {
        'num_images': len(matched),
        'psnr': round(float(psnr), 3),
        'fid': round(float(fid), 3),
        'lpips': round(float(lpips_val), 4) if lpips_val >= 0 else None
    }
}
write_scores_json(scores, '$OUTPUT')
"
