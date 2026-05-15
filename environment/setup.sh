#!/bin/sh
# Python dependency setup for the DDCM reproduction.
#
# Keep Python packages here rather than in container.def so package changes do
# not force a full Apptainer rebuild. The scheduler runs this before jobs.

set -eu

python3 -m pip install --break-system-packages uv

uv pip install --system \
    torch==2.5.1 \
    torchvision==0.20.1 \
    diffusers==0.32.2 \
    transformers==4.48.3 \
    accelerate==1.3.0 \
    huggingface_hub==0.28.1 \
    numpy \
    scipy \
    pillow \
    matplotlib \
    tqdm \
    safetensors \
    lpips \
    torch-fidelity

python3 - <<'PY'
import diffusers, lpips, numpy, PIL, safetensors, scipy, torch, torch_fidelity, torchvision, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("diffusers", diffusers.__version__)
print("transformers", transformers.__version__)
print("lpips", lpips.__version__ if hasattr(lpips, "__version__") else "ok")
print("safetensors", safetensors.__version__)
PY
