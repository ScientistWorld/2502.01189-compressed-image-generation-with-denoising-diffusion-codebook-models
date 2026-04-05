#!/bin/bash
# Run a baseline compression method as reference.
#
# Baselines: JPEG compression as a simple reference point.
# The paper uses BPG, HiFiC, PSC, PerCo as baselines.
# We implement a simple JPEG-based baseline since it's universally available.
#
# Usage:
#   bash scripts/baseline.sh [dataset] [quality]
#
# Examples:
#   bash scripts/baseline.sh kodak24 80   # JPEG quality 80 on Kodak24
#   bash scripts/baseline.sh div2k 60     # JPEG quality 60 on DIV2K

set -e

cd /home/user

DATASET="${1:-kodak24}"
QUALITY="${2:-60}"

echo "=== Baseline: JPEG Compression ==="
echo "Dataset: $DATASET"
echo "Quality: $QUALITY"

# Set up paths
DATA_DIR=""
case "$DATASET" in
    kodak24)
        DATA_DIR="/home/user/data/shared/datasets/kodak24"
        ;;
    div2k)
        DATA_DIR="/home/user/data/shared/datasets/div2k/DIV2K_valid_HR"
        ;;
    clic2020)
        DATA_DIR="/home/user/data/shared/datasets/clic2020"
        ;;
    *)
        DATA_DIR="/home/user/data/${DATASET}"
        ;;
esac

OUTPUT_DIR="/home/user/data/baseline/jpeg_q${QUALITY}/${DATASET}"
mkdir -p "$OUTPUT_DIR"

if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: Dataset not found at $DATA_DIR"
    exit 1
fi

echo "Processing images..."

# Compress with JPEG using PIL
python3 << 'PYEOF'
import os
import sys
from PIL import Image
import numpy as np

data_dir = os.environ.get('DATA_DIR', '/home/user/data/shared/datasets/kodak24')
output_dir = os.environ.get('OUTPUT_DIR', '/home/user/data/baseline/jpeg_q60/kodak24')
quality = int(os.environ.get('QUALITY', '60'))

os.makedirs(output_dir, exist_ok=True)

images = []
for fname in sorted(os.listdir(data_dir)):
    if not fname.endswith(('.png', '.jpg', '.jpeg')):
        continue
    in_path = os.path.join(data_dir, fname)
    base = os.path.splitext(fname)[0]

    # Load and save as JPEG with specified quality
    img = Image.open(in_path).convert('RGB')
    out_path = os.path.join(output_dir, f'{base}_jpeg_q{quality}.jpg')
    img.save(out_path, 'JPEG', quality=quality)

    # Compute BPP from file size
    size_bytes = os.path.getsize(out_path)
    w, h = img.size
    bpp = (size_bytes * 8) / (w * h)
    images.append((fname, bpp))
    print(f'  {fname}: {bpp:.4f} BPP')

# Print average BPP
avg_bpp = np.mean([b for _, b in images])
print(f'\nAverage BPP: {avg_bpp:.4f}')
print(f'Total images: {len(images)}')
PYEOF

echo ""
echo "=== Evaluating baseline ==="

# Run evaluation
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from eval.metrics import load_images_from_dir, compute_psnr_batch, compute_fid_patches, write_scores_json
import torch, os

orig_dir = os.environ.get('DATA_DIR', '/home/user/data/shared/datasets/kodak24')
decomp_dir = os.environ.get('OUTPUT_DIR', '/home/user/data/baseline/jpeg_q60/kodak24')
quality = os.environ.get('QUALITY', '60')

orig_data = load_images_from_dir(orig_dir)
decomp_data = load_images_from_dir(decomp_dir)

orig_dict = {os.path.basename(p): t for p, t in orig_data}
decomp_dict = {os.path.basename(p): t for p, t in decomp_data}

matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f'Matched {len(matched)} images')

orig_batch = torch.stack([orig_dict[k] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

psnr = compute_psnr_batch(orig_batch, decomp_batch)
fid = compute_fid_patches(orig_batch, decomp_batch, 64)

# Compute actual average BPP
bpps = []
for k in matched:
    base = os.path.splitext(k)[0]
    fpath = os.path.join(decomp_dir, f'{base}_jpeg_q{quality}.jpg')
    if os.path.exists(fpath):
        img = Image.open(fpath)
        w, h = img.size
        size_bytes = os.path.getsize(fpath)
        bpps.append((size_bytes * 8) / (w * h))

import numpy as np
avg_bpp = np.mean(bpps) if bpps else 0

print(f'PSNR: {psnr:.3f}')
print(f'FID: {fid:.3f}')
print(f'Average BPP: {avg_bpp:.4f}')

scores = {
    'jpeg_baseline': {
        'num_images': len(matched),
        'psnr': round(float(psnr), 3),
        'fid': round(float(fid), 3),
        'bpp': round(float(avg_bpp), 6),
        'quality': int(quality)
    }
}
write_scores_json(scores, 'scoring/scores.json')
"

echo ""
echo "Baseline evaluation complete!"
echo "Results written to scoring/scores.json"
