#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Install PyTorch from locally cached wheels (GPFS - fast, no download)
python3 -m pip install --no-cache-dir /home/user/data/shared/pip_cache/torch-2.5.1+cu121-cp312-cp312-linux_x86_64.whl \
    /home/user/data/shared/pip_cache/torchvision-0.20.1+cu121-cp312-cp312-linux_x86_64.whl

# Core ML dependencies
python3 -m pip install --no-cache-dir diffusers transformers accelerate
python3 -m pip install --no-cache-dir opencv-python timm scipy==1.14.1
python3 -m pip install --no-cache-dir matplotlib tqdm numpy Pillow pyyaml huggingface_hub torchmetrics lpips
