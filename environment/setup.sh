#!/bin/bash
# Setup script - runs in overlay on compute nodes.
# All packages installed from local pip cache (compute nodes have no internet).
set -e

echo "=== Setting up environment ==="
python3 --version

CACHE_DIR="/home/user/data/shared/pip_cache"
mkdir -p "$CACHE_DIR"

# Check if we have cached packages
NUM_CACHED=$(ls "$CACHE_DIR"/*.whl 2>/dev/null | wc -l)
echo "Found $NUM_CACHED cached wheel files"

# Install all packages from local cache
echo "Installing packages from local cache..."
cd /home/user

python3 -m pip install --no-cache-dir \
    --no-index \
    --find-links="$CACHE_DIR" \
    --break-system-packages \
    torch torchvision \
    diffusers transformers accelerate \
    opencv-python-headless timm scipy matplotlib tqdm Pillow pyyaml huggingface_hub \
    lpips torchmetrics \
    2>&1 | tail -20

echo "=== Environment setup complete ==="
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import torchmetrics; print('torchmetrics: ok')"
