#!/bin/bash
# Reproduce the DDCM paper results end-to-end.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This script reproduces the core claim: DDCM achieves competitive image
# compression on Kodak24 at low bitrates, demonstrating the method works.

set -e

cd /home/user

echo "================================================"
echo "DDCM Reproduction - Compressed Image Generation"
echo "================================================"

# Check prerequisites
echo ""
echo "[1/5] Checking prerequisites..."

# Check for SD model
HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME

if [ -d "/home/user/data/shared/models/stable-diffusion-2-1-base" ] || \
   [ -d "/home/user/data/shared/hf_cache/models--stabilityai--stable-diffusion-2-1-base" ] || \
   [ -d "/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base" ]; then
    echo "  [OK] Stable Diffusion 2.1 model found"
else
    echo "  [FAIL] Stable Diffusion 2.1 model NOT found. Run download.sh first."
    exit 1
fi

# Check for Kodak24 dataset
if [ "$(ls /home/user/data/shared/datasets/kodak24/*.png 2>/dev/null | wc -l)" -ge 24 ]; then
    echo "  [OK] Kodak24 dataset found (24 images)"
else
    echo "  [FAIL] Kodak24 dataset NOT found. Run download.sh first."
    exit 1
fi

echo ""
echo "[2/5] Compressing Kodak24 images with DDCM..."

# Run DDCM compression at multiple BPP levels
# K=8192, T=1000 → ~0.03 BPP (low rate)
# K=8192, T=1000 with MP → ~0.05 BPP (medium rate)
# K=8192, T=1000 with more MP → ~0.10 BPP (higher rate)

mkdir -p /home/user/data/compressed

# Configuration: K=256, T=1000, M=1, C=1 → ~0.030 BPP (matches paper's lowest BPP entry)
MODEL_ID="/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base"
K=256
T=1000
M=1
C=1

OUTPUT_DIR="/home/user/data/compressed/kodak24_K${K}_T${T}"

echo "  Config: K=$K, T=$T, M=$M, C=$C"

python3 /home/user/method/ddcm_work/latent_compression.py compress \
    --input_dir "/home/user/data/shared/datasets/kodak24" \
    --output_dir "$OUTPUT_DIR" \
    --model_id "$MODEL_ID" \
    -K "$K" \
    -T "$T" \
    -M "$M" \
    -C "$C" \
    --float16 \
    --gpu 0

echo "  Compressed images: $(find $OUTPUT_DIR -name '*_comp.png' | wc -l)"

echo ""
echo "[3/5] Decompressing..."
python3 /home/user/method/ddcm_work/latent_compression.py decompress \
    --input_dir "$OUTPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --float16 \
    --gpu 0

echo "  Decompressed images: $(find $OUTPUT_DIR -name '*_decomp.png' | wc -l)"

echo ""
echo "[4/5] Computing metrics..."
# Run evaluation
cd /home/user
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from eval.metrics import load_images_from_dir, compute_psnr_batch, compute_fid_patches, write_scores_json
import torch, os

orig_dir = '/home/user/data/shared/datasets/kodak24'
decomp_dir = '$OUTPUT_DIR'

orig_data = load_images_from_dir(orig_dir)
decomp_data = [(p, t) for p, t in load_images_from_dir(decomp_dir + '/decompressed') if '_decomp.png' in p]

# Match by filename (strip .png from originals and _decomp.png from decompressed)
orig_dict = {os.path.basename(p).replace('.png', ''): t for p, t in orig_data}
decomp_dict = {os.path.basename(p).replace('_decomp.png', ''): t for p, t in decomp_data}

matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f'  Matched {len(matched)} images')

orig_batch = torch.stack([orig_dict[k] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

psnr = compute_psnr_batch(orig_batch, decomp_batch)
fid = compute_fid_patches(orig_batch, decomp_batch, 64)

print(f'  PSNR: {psnr:.3f} dB')
print(f'  FID (64x64 patches): {fid:.3f}')

# BPP computation
import numpy as np
K = $K; T = $T; M = $M; C = $C
bpp = (T - 1) * (M * np.ceil(np.log2(K))) / (512 * 512)
print(f'  BPP (theoretical): {bpp:.6f}')

scores = {
    'kodak24_compression': {
        'num_images': len(matched),
        'psnr': round(float(psnr), 3),
        'fid': round(float(fid), 3),
        'bpp': round(float(bpp), 6),
        'config': {'K': K, 'T': T, 'M': M, 'C': C}
    }
}
write_scores_json(scores, 'scoring/scores.json')
"

echo ""
echo "[5/5] Results written to scoring/scores.json"
echo ""
echo "================================================"
echo "Reproduction complete!"
echo "================================================"
