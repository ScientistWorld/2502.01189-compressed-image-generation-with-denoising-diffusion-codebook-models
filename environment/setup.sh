#!/bin/bash
# Setup script - runs in overlay on compute nodes.
# The container from previous iteration had packages pre-installed.
# Re-install key packages in overlay to ensure latest versions are available.
set -e

echo "=== Setting up environment ==="
python3 --version

# Install uv if not available
python3 -m pip install --break-system-packages uv 2>/dev/null || true
export UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1

# Install key packages
echo "Installing/updating packages..."
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 2>/dev/null || \
uv pip install torch torchvision 2>/dev/null || true

uv pip install diffusers transformers accelerate 2>/dev/null || true
uv pip install opencv-python-headless timm scipy matplotlib tqdm Pillow pyyaml huggingface_hub 2>/dev/null || true
uv pip install lpips torchmetrics 2>/dev/null || true

echo "=== Environment setup complete ==="
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" 2>/dev/null || echo "torch check skipped"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')" 2>/dev/null || echo "diffusers check skipped"
python3 -c "import lpips; print('lpips: ok')" 2>/dev/null || echo "lpips check skipped"
