#!/bin/bash
# Run the DDCM method for compressed image generation.
#
# This script runs the DDCM compression on the test images.
#
# Usage:
#   bash scripts/method.sh [dataset] [config]
#
# Examples:
#   bash scripts/method.sh kodak24       # Compress Kodak24 images
#   bash scripts/method.sh div2k         # Compress DIV2K images
#   bash scripts/method.sh clic2020     # Compress CLIC2020 images

set -e

cd /home/user

DATASET="${1:-kodak24}"
MODEL_ID="${2:-/home/user/data/shared/hf_cache/models--Manojb--stable-diffusion-2-1-base}"
IMAGE_SIZE="${3:-512}"
K="${4:-8192}"
T="${5:-1000}"

echo "=== DDCM Method ==="
echo "Dataset: $DATASET"
echo "Model: $MODEL_ID"
echo "Image Size: $IMAGE_SIZE"
echo "K (codebook size): $K"
echo "T (timesteps): $T"

# Set up paths
DATA_DIR=""
case "$DATASET" in
    kodak24)
        DATA_DIR="/home/user/data/shared/datasets/kodak24"
        ;;
    div2k)
        DATA_DIR="/home/user/data/shared/datasets/div2k/DIV2K_valid_HR"
        ;;
    clic2020)
        DATA_DIR="/home/user/data/shared/datasets/clic2020"
        ;;
    *)
        DATA_DIR="/home/user/data/${DATASET}"
        ;;
esac

OUTPUT_DIR="/home/user/data/compressed/${DATASET}_K${K}_T${T}"
mkdir -p "$OUTPUT_DIR"

# Set up HuggingFace cache
HF_HOME=/home/user/data/shared/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HOME=$HF_HOME
# Check if model is downloaded (try both stabilityai and Manojb versions)
SD21_BASE_DIR="$HF_HOME/models--Manojb--stable-diffusion-2-1-base"
SD21_ALT_DIR="$HF_HOME/models--stabilityai--stable-diffusion-2-1-base"
if [ -d "$SD21_BASE_DIR" ]; then
    echo "SD 2.1 base model found at $SD21_BASE_DIR"
elif [ -d "$SD21_ALT_DIR" ]; then
    echo "SD 2.1 base model found at $SD21_ALT_DIR"
else
    echo "WARNING: SD 2.1 base model not found. GPU job will download it."
fi

if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: Dataset not found at $DATA_DIR"
    exit 1
fi

# Check if we have any images to process
NUM_IMAGES=$(find "$DATA_DIR" -maxdepth 1 \( -name "*.png" -o -name "*.jpg" \) 2>/dev/null | wc -l)
echo "Found $NUM_IMAGES images in $DATA_DIR"

if [ "$NUM_IMAGES" -eq 0 ]; then
    echo "ERROR: No images found in $DATA_DIR"
    exit 1
fi

echo "=== Running DDCM Compression ==="

# Run the DDCM compression using the repo's latent_compression.py
python3 /home/user/method/ddcm_work/latent_compression.py compress \
    --input_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_id "$MODEL_ID" \
    -K "$K" \
    -T "$T" \
    -M 1 \
    -C 1 \
    --float16 \
    --gpu 0 \
    2>&1 || {
        echo "ERROR: Compression failed"
        exit 1
    }

echo "=== Compression complete ==="
echo "Results saved to: $OUTPUT_DIR"

# Count compressed files
NUM_COMPRESSED=$(find "$OUTPUT_DIR" -name "*_comp.png" 2>/dev/null | wc -l)
echo "Compressed: $NUM_COMPRESSED images"

# Evaluate if we have results
if [ "$NUM_COMPRESSED" -gt 0 ]; then
    echo "=== Running Evaluation ==="
    # Decompress and evaluate
    python3 /home/user/method/ddcm_work/latent_compression.py decompress \
        --input_dir "$OUTPUT_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --float16 \
        --gpu 0 \
        2>&1 || {
            echo "WARNING: Decompression failed"
        }

    # Run evaluation
    bash /home/user/scripts/evaluate.sh "${DATASET}_compression" \
        "$DATA_DIR" \
        "$OUTPUT_DIR" \
        "scoring/scores.json"
fi
