#!/bin/sh
# Python dependency setup. The scheduler runs this in the writable overlay.

set -eu

LOG_DIR="/home/user/logs"
LOG_FILE="$LOG_DIR/setup_debug.log"
mkdir -p "$LOG_DIR"
exec >>"$LOG_FILE" 2>&1

echo "=== setup.sh start $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "python: $(command -v python3)"
echo "uv: ${PATH}"

export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --user uv
fi

# This submission only runs the evaluator on precomputed reconstructions, so
# keep the Python environment limited to scoring-time dependencies.
uv pip install --system \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1+cpu \
    torchvision==0.20.1+cpu

uv pip install --system \
    numpy \
    pillow \
    tqdm \
    safetensors \
    lpips \
    scipy \
    torch-fidelity

unset TRANSFORMERS_CACHE
python3 -c "import lpips, safetensors, torch, torch_fidelity, torchvision"
echo "=== setup.sh done $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
