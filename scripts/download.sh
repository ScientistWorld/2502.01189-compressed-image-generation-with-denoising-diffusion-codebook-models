#!/bin/bash
# Download all external resources needed for the DDCM reproduction.
#
# Estimated download size: ~6.3 GB
# Disk usage: ~6.6 GB in data/downloads/ after extraction/cache files.
#
# This script is idempotent and self-contained.

set -euo pipefail

cd /home/user

mkdir -p data/downloads data/downloads/hf_cache

echo "=== DDCM downloads ==="

echo "[1/4] Kodak24 dataset"
KODAK_DIR="/home/user/data/downloads/kodak24"
if [ "$(find "$KODAK_DIR" -maxdepth 1 -name 'kodim*.png' 2>/dev/null | wc -l)" -ge 24 ]; then
    echo "  Kodak24 already present at $KODAK_DIR"
else
    rm -rf "$KODAK_DIR"
    mkdir -p "$KODAK_DIR"
    # Verified 2026-04-15: raw.githubusercontent.com returns HTTP 200 for kodim01.png.
    for i in $(seq -w 1 24); do
        curl -fL "https://raw.githubusercontent.com/lemire/kodakimagecollection/master/kodim${i}.png" \
            -o "$KODAK_DIR/kodim${i}.png"
    done
fi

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
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "huggingface_hub"])
    from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Manojb/stable-diffusion-2-1-base",
    local_dir="/home/user/data/downloads/sd21-base",
    local_dir_use_symlinks=False,
    allow_patterns=[
        "model_index.json",
        "scheduler/*",
        "tokenizer/*",
        "text_encoder/*",
        "unet/*",
        "vae/*",
        "feature_extractor/*",
    ],
)
PY
fi

echo "[3/4] Torchvision InceptionV3 weights for fallback offline FID"
INCEPTION_FILE="/home/user/data/downloads/inception_v3_google-0cc3c7bd.pth"
TORCHVISION_INCEPTION_CACHE="/home/user/data/downloads/torch/hub/checkpoints/inception_v3_google-0cc3c7bd.pth"
if [ -f "$INCEPTION_FILE" ]; then
    echo "  InceptionV3 weights already present"
else
    # Verified 2026-04-15: download.pytorch.org returns HTTP 200.
    curl -fL "https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth" \
        -o "$INCEPTION_FILE"
fi
if [ ! -f "$TORCHVISION_INCEPTION_CACHE" ]; then
    install -Dm644 "$INCEPTION_FILE" "$TORCHVISION_INCEPTION_CACHE"
fi

echo "[4/4] torch-fidelity Inception weights for paper-scale offline FID"
FID_WEIGHTS="/home/user/data/downloads/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth"
if [ -f "$FID_WEIGHTS" ]; then
    echo "  torch-fidelity weights already present"
else
    mkdir -p "$(dirname "$FID_WEIGHTS")"
    # Verified 2026-04-15: GitHub release redirect returns HTTP 200 and 95,628,359 bytes.
    curl -fL "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth" \
        -o "$FID_WEIGHTS"
fi

echo "=== Download complete ==="
