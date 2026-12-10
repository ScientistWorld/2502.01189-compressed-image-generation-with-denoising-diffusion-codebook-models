#!/bin/bash
# Download all external resources needed for the DDCM reproduction.
#
# Estimated download size: ~5.4 GB
# Disk usage: ~5.4 GB in data/downloads/ plus 12 test images in eval/test/images/.
#
# This script is idempotent and self-contained.

set -euo pipefail

cd /home/user

mkdir -p data/downloads data/downloads/hf_cache

echo "=== DDCM downloads ==="

echo "[1/4] Kodak24 images"
# Development (train) images: the ids in eval/train/ids.txt, in data/downloads/kodak24.
# Held-out (test) images: fetched by eval/test/fetch_images.sh into eval/test/images
# (only the hidden test reads them).
KODAK_DIR="/home/user/data/downloads/kodak24"
mkdir -p "$KODAK_DIR"
chmod u+rwx "$KODAK_DIR"   # a killed evaluation may have left it locked
while IFS= read -r id; do
    [ -n "$id" ] || continue
    if [ ! -s "$KODAK_DIR/$id.png" ]; then
        # Verified 2026-04-16: r0k.us returns HTTP 200 for kodim01.png through kodim24.png.
        curl -fL --retry 3 "https://r0k.us/graphics/kodak/kodak/$id.png" -o "$KODAK_DIR/$id.png"
    fi
done < /home/user/eval/train/ids.txt
echo "  development images: $(ls "$KODAK_DIR"/*.png | wc -l) in $KODAK_DIR"
bash /home/user/eval/test/fetch_images.sh

echo "[2/4] Stable Diffusion 2.1-base weights"
SD_DIR="/home/user/data/downloads/sd21-base"
if [ -f "$SD_DIR/model_index.json" ] && [ -d "$SD_DIR/unet" ] && [ -d "$SD_DIR/vae" ]; then
    echo "  SD 2.1-base already present at $SD_DIR"
else
    rm -rf "$SD_DIR"
    python3 - <<'PY'
import os
import subprocess
import sys

try:
    from huggingface_hub import snapshot_download
except ImportError:
    target = "/home/user/data/downloads/_download_pydeps"
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "--break-system-packages",
        "--target",
        target,
        "huggingface_hub",
    ])
    sys.path.insert(0, target)
    from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Manojb/stable-diffusion-2-1-base",
    local_dir="/home/user/data/downloads/sd21-base",
    local_dir_use_symlinks=False,
    allow_patterns=[
        "model_index.json",
        "scheduler/*",
        "tokenizer/*",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "unet/config.json",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "feature_extractor/*",
    ],
)
PY
    find "$SD_DIR" -name '*.bin' -delete
fi

echo "[3/4] torch-fidelity Inception weights for FID (hash-checked by the evaluators)"
FID_WEIGHTS="/home/user/data/downloads/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth"
if [ -f "$FID_WEIGHTS" ]; then
    echo "  torch-fidelity weights already present"
else
    mkdir -p "$(dirname "$FID_WEIGHTS")"
    # Verified 2026-04-15: GitHub release redirect returns HTTP 200 and 95,628,359 bytes.
    curl -fL "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth" \
        -o "$FID_WEIGHTS"
fi

echo "[4/4] Torchvision AlexNet weights for LPIPS (hash-checked by the evaluators)"
ALEXNET_WEIGHTS="/home/user/data/downloads/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
if [ -f "$ALEXNET_WEIGHTS" ]; then
    echo "  AlexNet weights already present"
else
    mkdir -p "$(dirname "$ALEXNET_WEIGHTS")"
    # Verified 2026-05-15: download.pytorch.org returns HTTP 200.
    curl -fL "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth" \
        -o "$ALEXNET_WEIGHTS"
fi

echo "=== Download complete ==="
