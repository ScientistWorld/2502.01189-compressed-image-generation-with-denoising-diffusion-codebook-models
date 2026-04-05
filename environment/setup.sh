#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Install PyTorch with CUDA 12.1 support
uv pip install --system torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Core ML dependencies
uv pip install --system \
    diffusers \
    transformers \
    accelerate \
    opencv-python \
    timm \
    scipy==1.14.1 \
    matplotlib \
    tqdm \
    numpy \
    Pillow \
    pyyaml \
    huggingface_hub \
    torchmetrics \
    lpips

# Quality assessment packages (optional but needed for full evaluation)
uv pip install --system pyiqa || true

# facexlib for face restoration (optional)
uv pip install --system facexlib || true

# xformers for memory efficiency
uv pip install --system xformers || true

# Download Stable Diffusion 2.1 base model to shared cache
# Note: The login node may not have HuggingFace access.
# If download fails here, the compute node will download the model at job start.
echo "=== Attempting SD 2.1 base model download ==="
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
SD21_DIR="$HF_HOME/models--Manojb--stable-diffusion-2-1-base"
SD21_ALT_DIR="$HF_HOME/models--stabilityai--stable-diffusion-2-1-base"
if [ -d "$SD21_DIR" ]; then
    echo "SD 2.1 base already exists at $SD21_DIR, skipping"
elif [ -d "$SD21_ALT_DIR" ]; then
    echo "SD 2.1 base already exists at $SD21_ALT_DIR, skipping"
else
    echo "Downloading Manojb/stable-diffusion-2-1-base (public, no auth needed)..."
    mkdir -p "$(dirname "$SD21_DIR")"
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Manojb/stable-diffusion-2-1-base', local_dir='$SD21_DIR', local_dir_use_symlinks=False)
print('SD 2.1 base download complete')
" 2>&1 || echo "SD 2.1 base download skipped (login node may lack HuggingFace access)"
fi

# Download Kodak24 dataset
echo "=== Downloading Kodak24 dataset ==="
mkdir -p /home/user/data/shared/datasets/kodak24
if [ ! -f /home/user/data/shared/datasets/kodak24/kodim01.png ]; then
    cd /home/user/data/shared/datasets/kodak24
    for i in \$(seq -w 1 24); do
        wget -q -nc "http://r0k.us/graphics/kodak/kodim\${i}.png" || true
    done
    cd /
fi
echo "Kodak24 download complete"
