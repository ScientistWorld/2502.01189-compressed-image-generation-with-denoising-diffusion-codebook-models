#!/bin/bash
# Job script for DDCM reproduction.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access

set -e

cd /home/user

echo "=== DDCM Job Starting ==="
echo "Date: $(date)"
echo "GPU available: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"

# Set up HuggingFace cache
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/shared/hf_cache

echo "=== Step 1: Verify prerequisites ==="
# SD 2.1 base model (for 512x512 images like Kodak24)
# Using Manojb/stable-diffusion-2-1-base (public community copy, no auth needed)
SD21_DIR="$HF_HOME/models--Manojb--stable-diffusion-2-1-base"
SD21_ALT="$HF_HOME/models--stabilityai--stable-diffusion-2-1-base"
echo "Checking SD 2.1 base model..."
if [ -d "$SD21_DIR" ]; then
    echo "  [OK] SD 2.1 base found at $SD21_DIR"
elif [ -d "$SD21_ALT" ]; then
    echo "  [OK] SD 2.1 base found at $SD21_ALT"
    SD21_DIR="$SD21_ALT"
else
    echo "  [DOWNLOADING] SD 2.1 base not found. Attempting download (Manojb/public)..."
    mkdir -p "$(dirname "$SD21_DIR")"
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Manojb/stable-diffusion-2-1-base', local_dir='$SD21_DIR', local_dir_use_symlinks=False)
print('Download complete')
" 2>&1 || { echo "  [WARN] Download failed - will try without local dir"; }
fi

echo "Checking Kodak24 dataset..."
KODAK24_DIR="/home/user/data/shared/datasets/kodak24"
if [ -f "$KODAK24_DIR/kodim01.png" ]; then
    echo "  [OK] Kodak24 found"
else
    echo "  [FAIL] Kodak24 not found"
    ls /home/user/data/shared/datasets/kodak24/ 2>/dev/null || echo "Dir empty"
    exit 1
fi

echo "=== Step 2: Run DDCM compression on Kodak24 ==="
# Use the DDCM repo's implementation directly
# K=8192, T=1000 for ~0.03-0.15 BPP range
python3 /home/user/method/ddcm-repo/latent_compression.py compress \
    --input_dir "/home/user/data/shared/datasets/kodak24" \
    --output_dir "/home/user/data/compressed/kodak24_K8192_T1000" \
    --model_id "Manojb/stable-diffusion-2-1-base" \
    --K 8192 \
    --T 1000 \
    --M 1 \
    --C 1 \
    --float16 \
    --gpu 0 \
    2>&1

echo "=== Step 3: Decompress ==="
# Compress outputs go into {output_dir}/{out_prefix}/ subdirectory
# where out_prefix = T=1000_in999-0_K=8192_M=1_C=1_model=stable-diffusion-2-1-base
python3 /home/user/method/ddcm-repo/latent_compression.py decompress \
    --input_dir "/home/user/data/compressed/kodak24_K8192_T1000/T=1000_in999-0_K=8192_M=1_C=1_model=stable-diffusion-2-1-base" \
    --output_dir "/home/user/data/compressed/kodak24_K8192_T1000" \
    --float16 \
    --gpu 0 \
    2>&1

echo "=== Step 4: Evaluate ==="
python3 << 'PYEOF'
import sys
sys.path.insert(0, '/home/user')
from eval.metrics import load_images_from_dir, compute_psnr_batch, compute_fid_patches, compute_lpips_batch, write_scores_json
import torch, os, json, glob
import numpy as np

orig_dir = '/home/user/data/shared/datasets/kodak24'
# Decompressed images go to: {output_dir}/{out_prefix}/
# where out_prefix = T=1000_in999-0_K=8192_M=1_C=1_model=stable-diffusion-2-1-base
decomp_dir = '/home/user/data/compressed/kodak24_K8192_T1000/T=1000_in999-0_K=8192_M=1_C=1_model=stable-diffusion-2-1-base'
output_dir = '/home/user/data/compressed/kodak24_K8192_T1000'

orig_data = load_images_from_dir(orig_dir)
decomp_data = load_images_from_dir(decomp_dir)

orig_dict = {os.path.basename(p): t for p, t in orig_data}
# Decompressed images have _decomp.png suffix; strip it to match originals
decomp_dict = {}
for p, t in decomp_data:
    name = os.path.basename(p)
    if name.endswith('_decomp.png'):
        name = name[:-10] + '.png'  # replace _decomp.png with .png
    decomp_dict[name] = t

matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f'Matched {len(matched)} images: {matched}')

orig_batch = torch.stack([orig_dict[k] for k in matched])
decomp_batch = torch.stack([decomp_dict[k] for k in matched])

psnr = compute_psnr_batch(orig_batch, decomp_batch)
fid = compute_fid_patches(orig_batch, decomp_batch, 64)
lpips_val = compute_lpips_batch(orig_batch, decomp_batch)

# Compute actual BPP from bitstream files
bin_files = glob.glob(os.path.join(output_dir, '**', '*_noise_indices.bin'), recursive=True)
if bin_files:
    total_bits = 0
    for bf in bin_files:
        total_bits += os.path.getsize(bf) * 8
    avg_bits_per_image = total_bits / len(matched) if len(matched) > 0 else 0
    bpp = avg_bits_per_image / (512 * 512)
    print(f'BPP (from bitstreams): {bpp:.6f}')
else:
    K = 8192
    T = 1000
    bpp = (T - 1) * np.ceil(np.log2(K)) / (512 * 512)
    print(f'BPP (theoretical): {bpp:.6f}')

print(f'PSNR: {psnr:.3f} dB')
print(f'FID (64x64 patches): {fid:.3f}')
print(f'LPIPS: {lpips_val:.4f}')

scores = {
    'experiments': {
        'kodak24_compression': {
            'results': {
                'ddcm_K8192_T1000': {
                    'type': 'proposed',
                    'psnr': round(float(psnr), 3),
                    'fid': round(float(fid), 3),
                    'lpips': round(float(lpips_val), 4),
                    'bpp': round(float(bpp), 6),
                    'num_images': len(matched)
                }
            }
        }
    }
}
write_scores_json(scores, 'scoring/scores.json')
PYEOF

echo "=== Step 5: Run baseline (JPEG) ==="
mkdir -p /home/user/data/baseline/jpeg_q50
python3 << 'PYEOF'
from PIL import Image
import os
import numpy as np

data_dir = '/home/user/data/shared/datasets/kodak24'
out_dir = '/home/user/data/baseline/jpeg_q50'
os.makedirs(out_dir, exist_ok=True)

bpps = []
for fname in sorted(os.listdir(data_dir)):
    if not fname.endswith('.png'):
        continue
    img = Image.open(os.path.join(data_dir, fname)).convert('RGB')
    out_path = os.path.join(out_dir, fname.replace('.png', '.jpg'))
    img.save(out_path, 'JPEG', quality=50)
    w, h = img.size
    size_bytes = os.path.getsize(out_path)
    bpp = (size_bytes * 8) / (w * h)
    bpps.append(bpp)
    print(f'JPEG {fname}: {bpp:.4f} BPP')

avg_bpp = np.mean(bpps)
print(f'Avg JPEG BPP: {avg_bpp:.4f}')

# Load and evaluate JPEG baseline
from eval.metrics import load_images_from_dir, compute_psnr_batch, compute_fid_patches, compute_lpips_batch
import torch
jpeg_orig = load_images_from_dir(data_dir)
jpeg_decomp = load_images_from_dir(out_dir)
orig_d = {os.path.basename(p): t for p, t in jpeg_orig}
decomp_d = {os.path.basename(p): t for p, t in jpeg_decomp}
matched = sorted(set(orig_d.keys()) & set(decomp_d.keys()))
orig_batch = torch.stack([orig_d[k] for k in matched])
decomp_batch = torch.stack([decomp_d[k] for k in matched])
jpeg_psnr = compute_psnr_batch(orig_batch, decomp_batch)
jpeg_fid = compute_fid_patches(orig_batch, decomp_batch, 64)
jpeg_lpips = compute_lpips_batch(orig_batch, decomp_batch)
print(f'JPEG Baseline - PSNR: {jpeg_psnr:.3f}, FID: {jpeg_fid:.3f}, LPIPS: {jpeg_lpips:.4f}, BPP: {avg_bpp:.4f}')

# Append JPEG baseline to existing scores.json
scores_path = 'scoring/scores.json'
if os.path.exists(scores_path):
    with open(scores_path, 'r') as f:
        existing_scores = json.load(f)
else:
    existing_scores = {'experiments': {}}
if 'experiments' not in existing_scores:
    existing_scores['experiments'] = {}
if 'kodak24_compression' not in existing_scores['experiments']:
    existing_scores['experiments']['kodak24_compression'] = {'results': {}}
existing_scores['experiments']['kodak24_compression']['results']['jpeg_baseline'] = {
    'type': 'baseline',
    'psnr': round(float(jpeg_psnr), 3),
    'fid': round(float(jpeg_fid), 3),
    'lpips': round(float(jpeg_lpips), 4),
    'bpp': round(float(avg_bpp), 6),
    'num_images': len(matched)
}
with open(scores_path, 'w') as f:
    json.dump(existing_scores, f, indent=2)
print('JPEG baseline added to scores.json')
PYEOF

echo "=== Job Complete ==="
