#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Core ML dependencies (base SIF already has torch; only install missing packages)
python3 -m pip install --no-cache-dir diffusers transformers accelerate
python3 -m pip install --no-cache-dir opencv-python timm scipy==1.14.1
python3 -m pip install --no-cache-dir matplotlib tqdm numpy Pillow pyyaml huggingface_hub torchmetrics lpips
