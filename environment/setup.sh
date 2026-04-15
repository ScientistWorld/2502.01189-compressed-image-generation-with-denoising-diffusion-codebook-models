#!/bin/bash
# Python dependency setup. The scheduler runs this in the writable overlay.

set -euo pipefail

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --user uv
fi

uv pip install --system \
    torch==2.5.1 \
    torchvision==0.20.1 \
    numpy \
    scipy \
    pillow \
    matplotlib \
    tqdm \
    diffusers==0.31.0 \
    transformers==4.46.3 \
    accelerate==1.0.1 \
    safetensors \
    huggingface_hub \
    lpips \
    torch-fidelity \
    timm \
    opencv-python-headless

python3 - <<'PY'
import torch, diffusers, transformers, safetensors
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("diffusers", diffusers.__version__)
print("transformers", transformers.__version__)
print("safetensors", safetensors.__version__)
PY
