#!/bin/bash
# Install Python packages into the container.
# This runs in an overlay on compute nodes - compute nodes have internet access.
set -e

cd /home/user

echo "=== Setting up Python environment ==="
echo "Python: $(python3 --version)"
echo "Pip: $(python3 -m pip --version)"

# Install PyTorch with CUDA 12.1 support from PyTorch official index
# Using --extra-index-url for CUDA 12.1 wheels
echo "Installing PyTorch..."
python3 -m pip install --no-cache-dir \
    torch torchvision \
    --extra-index-url https://download.pytorch.org/whl/cu121

# Install remaining packages
echo "Installing remaining packages..."
python3 -m pip install --no-cache-dir \
    diffusers transformers accelerate \
    opencv-python-headless timm scipy \
    matplotlib tqdm Pillow pyyaml huggingface_hub \
    torchmetrics lpips

echo "=== Environment setup complete ==="
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
