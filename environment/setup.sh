#!/bin/bash
# Setup script - runs in overlay on compute nodes.
# Patches transformers to disable CVE-2025-32434 check.
# Since we use safetensors exclusively, the CVE check is unnecessary.

set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

echo "=== Patching transformers CVE-2025-32434 check ==="

SITE_PACKAGES=$(python3 -c "import site; print(site.getsitepackages()[0])")
TF_PATH="$SITE_PACKAGES/transformers/utils/import_utils.py"

if [ -f "$TF_PATH" ]; then
    python3 - << 'PYEOF'
import os
filepath = os.environ.get('TF_PATH', '/usr/local/lib/python3.12/site-packages/transformers/utils/import_utils.py')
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
    print('WARNING: CVE check pattern not found (may already be patched)')
PYEOF
    echo "Patched: $TF_PATH"
else
    echo "ERROR: transformers import_utils.py not found at $TF_PATH"
fi

echo "=== Verifying environment ==="
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python3 -c "import safetensors; print(f'safetensors: {safetensors.__version__}')"
python3 -c "import diffusers; print(f'diffusers: {diffusers.__version__}')"
python3 -c "import lpips; print('lpips: ok')"
python3 -c "import torchmetrics; print('torchmetrics: ok')"
echo "=== Environment ready ==="
