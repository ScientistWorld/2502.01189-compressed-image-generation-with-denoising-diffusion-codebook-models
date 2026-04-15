#!/bin/bash
# Download all data and models needed for DDCM compressed image generation.
#
# Note: The login node may not have HuggingFace access.
# If HuggingFace downloads fail, the GPU job will download models at runtime.
#
# This script is idempotent — safe to run multiple times.
# It skips files that already exist.

set -e

# Use shared directories for downloads (accessible from compute nodes)
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME

cd /home/user

echo "=== DDCM Download Script ==="
echo "HF_HOME: $HF_HOME"

# ============================================================================
# 0. Pre-download PyTorch 2.6+ wheels for container build
# (needed because container.def cannot install PyTorch 2.6+ from pip index
#  since it's only available for CUDA 12.6+ but base image has CUDA 12.1)
# Total: ~516 MB
# ============================================================================
echo "[1/7] Downloading PyTorch wheels (for container build)"
mkdir -p /home/user/data/shared/wheels
if [ -f "/home/user/data/shared/wheels/torch-2.11.0-cp312-cp312-manylinux_2_28_x86_64.whl" ]; then
    echo "  PyTorch wheels already present"
else
    pip download torch torchvision torchaudio --no-deps \
        -d /home/user/data/shared/wheels \
        --python-version 3.12 --platform manylinux_2_28_x86_64 --abi cp312 \
        2>&1 | grep -E "Downloading|Saved|ERROR|Successfully" | head -10
    echo "  PyTorch wheels downloaded (~516 MB total)"
fi

# ============================================================================
# 1. Stable Diffusion 2.1 Base Model (for 512x512 images like Kodak24)
# Using Manojb/stable-diffusion-2-1-base (public community copy, no auth needed)
# ============================================================================
echo "[1/6] Downloading Stable Diffusion 2.1 base..."
SD21_BASE_DIR="$HF_HOME/models--Manojb--stable-diffusion-2-1-base"
SD21_ALT_DIR="$HF_HOME/models--stabilityai--stable-diffusion-2-1-base"
SD21_HUB_DIR="$HF_HOME/hub/models--Manojb--stable-diffusion-2-1-base"

if [ -f "$SD21_HUB_DIR/snapshots/"*/unet/diffusion_pytorch_model.bin ] 2>/dev/null; then
    echo "  SD 2.1 base complete in hub cache, skipping"
elif [ -d "$SD21_BASE_DIR" ]; then
    echo "  SD 2.1 base (flat format) exists, setting up hub cache..."
    mkdir -p "$SD21_HUB_DIR/snapshots"
    SNAPSHOT_HASH=$(ls -d "$SD21_HUB_DIR/snapshots"/*/ 2>/dev/null | head -1 | xargs basename) || true
    if [ -z "$SNAPSHOT_HASH" ]; then
        SNAPSHOT_HASH="0094d483a120f3f33dafbd187ea4aa60d10de75c"
        mkdir -p "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH"
    fi

    # Copy unet weights (prefer safetensors, fall back to bin)
    if [ ! -f "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/unet/diffusion_pytorch_model.safetensors" ]; then
        mkdir -p "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/unet"
        if [ -f "$SD21_BASE_DIR/unet/diffusion_pytorch_model.safetensors" ]; then
            cp "$SD21_BASE_DIR/unet/diffusion_pytorch_model.safetensors" "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/unet/"
        elif [ -f "$HF_HOME/unet/diffusion_pytorch_model.safetensors" ]; then
            cp "$HF_HOME/unet/diffusion_pytorch_model.safetensors" "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/unet/"
        fi
    fi

    # Copy VAE weights (prefer safetensors, fall back to bin)
    if [ ! -f "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/vae/diffusion_pytorch_model.safetensors" ]; then
        mkdir -p "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/vae"
        if [ -f "$SD21_BASE_DIR/vae/diffusion_pytorch_model.safetensors" ]; then
            cp "$SD21_BASE_DIR/vae/diffusion_pytorch_model.safetensors" "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/vae/"
        elif [ -f "$HF_HOME/vae/diffusion_pytorch_model.safetensors" ]; then
            cp "$HF_HOME/vae/diffusion_pytorch_model.safetensors" "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/vae/"
        fi
    fi

    # Copy text_encoder weights (prefer safetensors, fall back to bin)
    if [ ! -f "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/text_encoder/pytorch_model.bin" ]; then
        mkdir -p "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/text_encoder"
        if [ -f "$HF_HOME/models--Manojb--stable-diffusion-2-1-base/text_encoder/pytorch_model.bin" ]; then
            cp "$HF_HOME/models--Manojb--stable-diffusion-2-1-base/text_encoder/pytorch_model.bin" "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/text_encoder/"
        fi
    fi
    # Create symlink if needed: diffusers expects diffusion_pytorch_model.bin
    if [ -f "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/text_encoder/pytorch_model.bin" ] && [ ! -f "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/text_encoder/diffusion_pytorch_model.bin" ]; then
        ln -sf pytorch_model.bin "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/text_encoder/diffusion_pytorch_model.bin"
    fi

    # Verify the snapshot is complete
    echo "  Verifying snapshot integrity..."
    MISSING=""
    for subdir in unet vae text_encoder scheduler feature_extractor tokenizer; do
        count=$(ls "$SD21_HUB_DIR/snapshots/$SNAPSHOT_HASH/$subdir/" 2>/dev/null | wc -l)
        if [ "$count" -le 1 ]; then
            MISSING="$MISSING $subdir"
        fi
    done
    if [ -n "$MISSING" ]; then
        echo "  WARNING: Missing files in:$MISSING"
    else
        echo "  Snapshot verified complete"
    fi

    echo "  Hub cache setup complete"
elif [ -d "$SD21_ALT_DIR" ]; then
    echo "  SD 2.1 base (stabilityai) already exists, skipping"
else
    echo "  Downloading SD 2.1 base..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Manojb/stable-diffusion-2-1-base', local_dir='$SD21_BASE_DIR', local_dir_use_symlinks=False)
print('SD 2.1 base downloaded successfully')
" 2>&1 || echo "Download failed (login node may lack HuggingFace access - GPU job will retry)"
fi

# ============================================================================
# 2. Kodak24 Dataset (should already be present from previous download)
# ============================================================================
echo "[2/6] Checking Kodak24 dataset..."
KODAK_DIR="/home/user/data/shared/datasets/kodak24"
mkdir -p "$KODAK_DIR"
if [ "$(ls $KODAK_DIR/*.png 2>/dev/null | wc -l)" -ge 24 ]; then
    echo "  Kodak24 already exists ($KODAK_DIR, 24 images)"
else
    echo "  Downloading Kodak24..."
    for i in $(seq -w 1 24); do
        wget -nc -q "http://r0k.us/graphics/kodak/kodim${i}.png" -P "$KODAK_DIR" || true
    done
    echo "  Kodak24 downloaded"
fi

# ============================================================================
# 3. DIV2K Dataset
# ============================================================================
echo "[3/6] Checking DIV2K dataset..."
DIV2K_DIR="/home/user/data/shared/datasets/div2k/DIV2K_valid_HR"
mkdir -p "$DIV2K_DIR"
if [ "$(ls $DIV2K_DIR/*.png 2>/dev/null | wc -l)" -ge 100 ]; then
    echo "  DIV2K already exists"
else
    echo "  DIV2K needs download"
fi

# ============================================================================
# 4. CLIC2020 Dataset
# ============================================================================
echo "[4/6] Checking CLIC2020 dataset..."
CLIC_DIR="/home/user/data/shared/datasets/clic2020"
mkdir -p "$CLIC_DIR"
echo "  CLIC2020: may need manual download from compression.cc/2020"

# ============================================================================
# 5. Verify model cache
# ============================================================================
echo "[5/6] Verifying model cache..."
ls $HF_HOME/models--*/ 2>/dev/null | head -3 || echo "  No HF models cached"

# ============================================================================
# 6. Verify Python packages
# ============================================================================
echo "[6/6] Verifying Python packages..."
python3 -c "import timm; print('  timm available')" 2>/dev/null || echo "  timm not installed"
python3 -c "import lpips; print('  lpips available')" 2>/dev/null || echo "  lpips not installed"
python3 -c "import torchmetrics; print('  torchmetrics available')" 2>/dev/null || echo "  torchmetrics not installed"

# ============================================================================
# 6. Inception V3 weights for FID (torchvision needs these for offline FID)
# torchvision InceptionV3 downloads from download.pytorch.org
# We store in /home/user/data/downloads (workspace GPFS, bind-mounted in container)
# so the weights are accessible inside the container.
# Total: ~104 MB
# ============================================================================
echo "[6/6] Downloading Inception V3 weights for FID..."
mkdir -p /home/user/data/downloads
# The filename uses the URL hash (first 8 chars of SHA1 of the download URL).
# torchvision 0.20.1 uses URL with hash 9658852f.
INCEPTION_URL="https://download.pytorch.org/models/inception_v3_google-9658852f.pth"
INCEPTION_FILE="inception_v3_google-9658852f.pth"
if [ -f "/home/user/data/downloads/$INCEPTION_FILE" ]; then
    echo "  Inception V3 weights already present at /home/user/data/downloads/$INCEPTION_FILE"
elif [ -f "/home/user/shared/hf_cache/torch/hub/$INCEPTION_FILE" ]; then
    cp "/home/user/shared/hf_cache/torch/hub/$INCEPTION_FILE" "/home/user/data/downloads/$INCEPTION_FILE"
    echo "  Copied Inception V3 weights from HF cache to workspace"
else
    wget -nc -q "$INCEPTION_URL" -O "/home/user/data/downloads/$INCEPTION_FILE"
    echo "  Inception V3 weights downloaded to /home/user/data/downloads/$INCEPTION_FILE"
fi

echo ""
echo "=== Download Complete ==="
