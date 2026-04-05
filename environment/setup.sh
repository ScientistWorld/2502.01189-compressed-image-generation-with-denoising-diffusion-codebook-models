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
