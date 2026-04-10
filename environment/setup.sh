#!/bin/bash
# Install Python packages into the container overlay.
set -e

cd /home/user

# Install pip
python3 -m ensurepip --upgrade 2>/dev/null || true

# Install PyTorch with CUDA 12.1 support from PyPI
# Using --extra-index-url for CUDA 12.1 wheels
python3 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining packages
python3 -m pip install diffusers transformers accelerate
python3 -m pip install opencv-python timm scipy
python3 -m pip install matplotlib tqdm numpy Pillow pyyaml huggingface_hub torchmetrics lpips
