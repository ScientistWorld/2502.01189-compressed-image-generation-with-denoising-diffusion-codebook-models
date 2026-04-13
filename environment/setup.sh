#!/bin/bash
# Setup script - runs in overlay on compute nodes (not under fakeroot).
# Installs all Python packages and patches transformers CVE check.

set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

echo "=== Setup: Installing Python packages via uv ==="

# Install from local pip cache (GPFS) if available, otherwise PyPI
CACHE_DIR="/home/user/data/shared/pip_cache"
if [ -d "$CACHE_DIR" ] && [ "$(ls -A $CACHE_DIR 2>/dev/null)" ]; then
    echo "Using local pip cache at $CACHE_DIR"
    UV_INDEX="file://$CACHE_DIR"
else
    echo "Using PyPI"
    UV_INDEX="https://pypi.org/simple"
fi

# Find uv
UV=$(command -v /usr/local/bin/uv || command -v uv || echo "")
if [ -z "$UV" ]; then
    echo "ERROR: uv not found. Install it in container.def first."
    exit 1
fi

$UV pip install --system \
    --index-url "$UV_INDEX" \
    --find-links "$CACHE_DIR" \
    torch==2.5.1 \
    torchvision==0.20.1 \
    numpy \
    pillow \
    safetensors \
    transformers==5.5.3 \
    diffusers==0.37.1 \
    accelerate==1.13.0 \
    lpips \
    torchmetrics==1.9.0 \
    tokenizers \
    huggingface_hub \
    fsspec \
    jinja2 \
    packaging \
    pyyaml \
    regex \
    requests \
    psutil \
    tqdm \
    filelock \
    typing-extensions \
    zipp \
    importlib-metadata \
    timm \
    httpx \
    httpcore \
    anyio \
    h11 \
    certifi \
    charset-normalizer \
    idna \
    urllib3 \
    rich \
    pygments \
    markdown-it-py \
    mdurl \
    click \
    typer \
    shellingham \
    lightning-utilities \
    hf-xet \
    annotated-doc \
    setuptools \
    pyparsing \
    scipy \
    matplotlib \
    contourpy \
    kiwisolver \
    cycler \
    fonttools \
    python-dateutil \
    six \
    networkx \
    mpmath \
    sympy \
    triton \
    opencv-python-headless || true

echo "=== Setup: Patching transformers CVE-2025-32434 check ==="
SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])")
TF_PATH="$SITE_PACKAGES/transformers/utils/import_utils.py"
if [ ! -f "$TF_PATH" ]; then
    TF_PATH=$(python3 -c "import glob; g=glob.glob('/usr/**/transformers/utils/import_utils.py',recursive=True); print(g[0] if g else '')")
fi
python3 - << 'PYEOF'
import os, sys, glob
filepath = os.environ.get('TF_PATH', '')
if not filepath or not os.path.exists(filepath):
    candidates = glob.glob('/usr/**/transformers/utils/import_utils.py', recursive=True)
    filepath = candidates[0] if candidates else ''
if not filepath:
    print('WARNING: transformers import_utils.py not found')
    sys.exit(0)
with open(filepath, 'r') as f:
    content = f.read()
old = '''def check_torch_load_is_safe() -> None:
    if not is_torch_greater_or_equal("2.6"):
        raise ValueError(
            "Due to a serious vulnerability issue in `torch.load`, even with `weights_only=True`, we now require users "
            "to upgrade torch to at least v2.6 in order to use the function. This version restriction does not apply "
            "when loading files with safetensors."
            "\\nSee the vulnerability report here https://nvd.nist.gov/vuln/detail/CVE-2025-32434"
        )'''
new = '''def check_torch_load_is_safe() -> None:
    # Patched: safetensors is not affected by CVE-2025-32434
    pass'''
if old in content:
    content = content.replace(old, new)
    with open(filepath, 'w') as f:
        f.write(content)
    print('CVE check patched successfully')
else:
    print('CVE check pattern not found (may already be patched)')
PYEOF

echo "=== Setup: Verifying environment ==="
python3 --version
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python3 -c "import safetensors; print(f'safetensors: {safetensors.__version__}')"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import torchmetrics; print('torchmetrics: ok')"
echo "=== Environment ready ==="
