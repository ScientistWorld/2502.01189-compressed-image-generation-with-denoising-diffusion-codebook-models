#!/bin/bash
# Setup script - runs in overlay on compute nodes.
# All packages are pre-installed in the container during Docker build.
# This script verifies the environment is ready.

# Force offline mode for HuggingFace to prevent any network calls
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

echo "=== Verifying environment ==="
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python3 -c "import safetensors; print(f'safetensors: {safetensors.__version__}')"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import torchmetrics; print('torchmetrics: ok')"

echo "=== Environment ready ==="
