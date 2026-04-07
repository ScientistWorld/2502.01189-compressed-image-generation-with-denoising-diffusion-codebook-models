#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Install pip for Python 3.12
python3.12 -m ensurepip --upgrade 2>/dev/null || true
curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12 || true

# Install PyTorch with CUDA 12.1 from locally cached wheel
python3.12 -m pip install --no-cache-dir /home/user/data/shared/pip_cache/torch-2.5.1+cu121-cp312-cp312-linux_x86_64.whl

# Install remaining packages in batches
python3.12 -m pip install --no-cache-dir /home/user/data/shared/pip_cache/torchvision-0.20.1+cu121-cp312-cp312-linux_x86_64.whl
python3.12 -m pip install --no-cache-dir diffusers transformers accelerate
python3.12 -m pip install --no-cache-dir opencv-python timm scipy==1.14.1
python3.12 -m pip install --no-cache-dir matplotlib tqdm numpy Pillow pyyaml huggingface_hub torchmetrics lpips
