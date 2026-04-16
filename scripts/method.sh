#!/bin/bash
# Run the paper's DDCM image compression method.

set -euo pipefail

cd /home/user

DATASET="${1:-kodak24}"
MODEL_ID="${2:-/home/user/data/downloads/sd21-base}"
K="${3:-256}"
T="${4:-1000}"
M="${5:-1}"
C="${6:-1}"

export HF_HOME=/home/user/data/downloads/hf_cache
export TRANSFORMERS_CACHE="$HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

case "$DATASET" in
    kodak24) DATA_DIR="/home/user/data/downloads/kodak24" ;;
    *) DATA_DIR="/home/user/data/downloads/$DATASET" ;;
esac

OUTPUT_DIR="/home/user/data/compressed/${DATASET}_K${K}_T${T}"
mkdir -p "$OUTPUT_DIR"

if [ ! -d "$DATA_DIR" ]; then
    echo "Dataset missing: $DATA_DIR"
    exit 1
fi
if [ ! -d "$MODEL_ID" ]; then
    echo "Model missing: $MODEL_ID"
    exit 1
fi

python3 /home/user/method/ddcm_work/latent_compression.py roundtrip \
    --input_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_id "$MODEL_ID" \
    -K "$K" \
    -T "$T" \
    -M "$M" \
    -C "$C" \
    --float16 \
    --gpu 0

bash /home/user/scripts/evaluate.sh "${DATASET}_compression" "$DATA_DIR" "$OUTPUT_DIR" "/home/user/scoring/scores.json" 512 "$K" "$T" "$M" "$C"
