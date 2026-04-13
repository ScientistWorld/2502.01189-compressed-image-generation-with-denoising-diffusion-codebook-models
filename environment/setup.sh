#!/bin/bash
# Setup script - runs in overlay on compute nodes.
# All Python packages are pre-installed in the container via container.def %post.
# setup.sh only sets environment variables and does a quick verification.

set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=== Setup: Verifying environment ==="
python3 --version
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" || { echo "torch import failed"; exit 1; }
python3 -c "import safetensors; print(f'safetensors: {safetensors.__version__}')" || { echo "safetensors import failed"; exit 1; }
# Skip diffusers/sympy import in verification - can cause filesystem transport errors
echo "torch and safetensors: OK"
echo "=== Environment ready ==="