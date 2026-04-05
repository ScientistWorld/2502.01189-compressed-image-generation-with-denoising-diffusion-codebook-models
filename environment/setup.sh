#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Install PyTorch with CUDA support from PyTorch index
# (CUDA drivers are provided by the host compute node, not the container image)
python3 -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Core ML dependencies (install in smaller batches)
python3 -m pip install --no-cache-dir diffusers transformers accelerate
python3 -m pip install --no-cache-dir opencv-python timm scipy==1.14.1
python3 -m pip install --no-cache-dir matplotlib tqdm numpy Pillow pyyaml huggingface_hub torchmetrics lpips
