#!/bin/bash
# Install Python packages into the container.
# This runs in an overlay on compute nodes.
set -e

cd /home/user

echo "=== Setting up Python environment ==="
echo "Python: $(python3 --version)"
echo "Pip: $(python3 -m pip --version)"

# Install uv if not available
python3 -m pip install --break-system-packages uv 2>/dev/null || true
export UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1

# Install PyTorch with CUDA 12.1 support
echo "Installing PyTorch..."
uv pip install \
    torch torchvision \
    --extra-index-url https://download.pytorch.org/whl/cu121

# Install remaining packages
echo "Installing remaining packages..."
uv pip install \
    diffusers transformers accelerate \
    opencv-python-headless timm scipy \
    matplotlib tqdm Pillow pyyaml huggingface_hub \
    torchmetrics lpips torch-fidelity

echo "=== Environment setup complete ==="
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import torch_fidelity; print('torch_fidelity: ok')"
