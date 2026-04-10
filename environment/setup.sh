#!/bin/bash
# Setup script - runs in overlay on compute nodes.
# All packages are pre-installed in the container during Docker build.
# This script verifies the environment is ready.

echo "=== Verifying environment ==="
python3 --version

echo "Checking PyTorch..."
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

echo "Checking key packages..."
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import torchmetrics; print('torchmetrics: ok')"

echo "=== Environment ready ==="
