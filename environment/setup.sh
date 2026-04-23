#!/bin/sh
# Runtime setup is intentionally minimal because the scheduler has been failing
# before running setup installs. The evaluator dependencies are baked into the
# container in %post, and setup only verifies that the image is ready.

set -eu

python3 - <<'PY'
import lpips, numpy, PIL, safetensors, scipy, torch, torch_fidelity, torchvision
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("lpips", lpips.__version__ if hasattr(lpips, "__version__") else "ok")
print("safetensors", safetensors.__version__)
PY
