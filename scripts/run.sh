#!/bin/bash
# Job script for DDCM reproduction - Initial container test
#
# This runs inside compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access

set -e

cd /home/user

echo "=== DDCM Container Test ==="
echo "Date: $(date)"
echo "GPU available: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"

# Set up HuggingFace cache
export HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=/home/user/data/shared/hf_cache

echo "=== Step 1: Test Python and PyTorch ==="
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"

echo "=== Step 2: Test HuggingFace model loading ==="
python3 -c "
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
print('Diffusers loaded successfully')
print(f'DDIMScheduler available: {DDIMScheduler is not None}')
print(f'StableDiffusionPipeline available: {StableDiffusionPipeline is not None}')
"

echo "=== Step 3: Test loading SD 2.1 model ==="
python3 -c "
import torch
from diffusers import StableDiffusionPipeline
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')
pipeline = StableDiffusionPipeline.from_pretrained(
    'Manojb/stable-diffusion-2-1-base',
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    safety_checker=None,
    requires_safety_checker=False,
).to(device)
print(f'Model loaded on: {pipeline.device}')
print(f'Model type: {type(pipeline.unet).__name__}')
"

echo "=== Container test PASSED ==="
