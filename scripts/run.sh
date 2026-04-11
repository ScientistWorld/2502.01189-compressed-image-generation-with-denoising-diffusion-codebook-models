#!/bin/bash
# run.sh - Convert model weights to safetensors then run DDCM compression
set -e

cd /home/user

# Set offline mode
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== Step 1: Convert unet weights to safetensors ==="
echo "Date: $(date)"

# Check if conversion already done
UNET_SAFETENSORS="/home/user/data/shared/hf_cache/hub/models--Manojb--stable-diffusion-2-1-base/snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c/unet/diffusion_pytorch_model.safetensors"
if [ -f "$UNET_SAFETENSORS" ]; then
    echo "Safetensors already exists, skipping conversion"
else
    echo "Converting unet weights from pickle-zip to safetensors..."
    python3 << 'PYEOF'
import os
import zipfile
import io
import pickle
import torch
import safetensors.torch

hub_dir = "/home/user/data/shared/hf_cache/hub/models--Manojb--stable-diffusion-2-1-base/snapshots/0094d483a120f3f33dafbd187ea4aa60d10de75c"
unet_src = os.path.join(hub_dir, "unet/diffusion_pytorch_model.bin")
unet_dst = os.path.join(hub_dir, "unet/diffusion_pytorch_model.safetensors")

print(f"Source: {unet_src}")
print(f"Target: {unet_dst}")
print(f"Source size: {os.path.getsize(unet_src) / 1024**2:.1f} MB")

# Read pickle from zip
with zipfile.ZipFile(unet_src, 'r') as z:
    pkl_data = z.read('archive/data.pkl')
print(f"Pickle data: {len(pkl_data) / 1024:.1f} KB")

# Create storage resolver
class StorageResolver:
    def __init__(self):
        self.storages = {}
    def persistent_load(self, saved_id, elements):
        typ, data, pos, size = saved_id
        if typ == 'storage':
            dtype_name = elements[pos]
            dtype_map = {
                'FloatStorage': torch.float32,
                'HalfStorage': torch.float16,
                'BFloat16Storage': torch.bfloat16,
            }
            dtype = dtype_map.get(dtype_name, torch.float32)
            storage = torch.storage.TypedStorage(dtype=dtype, device='cpu')
            key = len(self.storages)
            self.storages[key] = (storage, size)
            return storage
        elif typ == 'nested_storage':
            return elements[pos]
        else:
            raise RuntimeError(f"Unknown type: {typ}")

resolver = StorageResolver()
bio = io.BytesIO(pkl_data)
state_dict = pickle.load(bio, persistent_load=resolver.persistent_load)
print(f"Loaded state dict with {len(state_dict)} keys")

# Save as safetensors
safetensors.torch.save_file(state_dict, unet_dst)
print(f"Saved safetensors: {os.path.getsize(unet_dst) / 1024**2:.1f} MB")
print("Conversion complete!")
PYEOF
fi

echo ""
echo "=== Step 2: DDCM Compression on Kodak24 ==="
echo "Date: $(date)"

KODAK_DIR="/home/user/data/shared/datasets/kodak24"
MODEL_ID="Manojb/stable-diffusion-2-1-base"
OUTPUT_DIR="/home/user/data/compressed/kodak24_K256_T1000"
mkdir -p "$OUTPUT_DIR"

K=256; T=1000; M=1; C=1

cd /home/user/method/ddcm_work
echo "Compressing Kodak24 images (K=$K, T=$T, M=$M, C=$C)..."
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
echo "Compressed images: $NUM_COMP"

if [ "$NUM_COMP" -lt 1 ]; then
    echo "ERROR: Compression produced no images!"
    exit 1
fi

echo ""
echo "=== Step 3: DDCM Decompression ==="
python3 latent_compression.py decompress \
    --input_dir "$OUTPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --float16 \
    --gpu 0 2>&1 | tee /home/user/logs/decompress_K${K}_T${T}.log

NUM_DECOMP=$(find "$OUTPUT_DIR" -name '*_decomp.png' 2>/dev/null | wc -l)
echo "Decompressed images: $NUM_DECOMP"

echo ""
echo "=== Step 4: Evaluate ==="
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

# Load original images
orig_data = load_images_from_dir(KODAK_DIR)
print(f"  Original: {len(orig_data)} images")
orig_dict = {os.path.basename(p): t for p, t in orig_data}

# Load decompressed images - recursive glob for subdirectory
decomp_files = glob.glob(os.path.join(OUTPUT_DIR, '**', '*_decomp.png'), recursive=True)
print(f"  Decompressed files: {len(decomp_files)}")
decomp_dict = {}
for p in decomp_files:
    basename = os.path.basename(p)
    key = basename.replace('_decomp.png', '')
    img = Image.open(p).convert('RGB')
    decomp_dict[key] = pil_to_tensor(img)

# Match by base name
matched = sorted(set(orig_dict.keys()) & set(decomp_dict.keys()))
print(f"  Matched: {len(matched)} images")

if len(matched) == 0:
    print("  No matches found!")
    print(f"    Original keys: {sorted(orig_dict.keys())[:5]}")
    print(f"    Decompressed keys: {sorted(decomp_dict.keys())[:5]}")
    sys.exit(1)

orig_batch = torch.stack([orig_dict[k] for k in matched])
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

# FID
fid = -1.0
try:
    fid = float(compute_fid_patches(orig_batch, decomp_batch, 64))
    print(f"  FID (64x64 patches): {fid:.3f}")
except Exception as e:
    print(f"  FID: error ({e})")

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
echo "=== Done ==="
echo "Date: $(date)"
