#!/bin/bash
# Lightweight JPEG baseline for sanity-checking the compression evaluation.

set -euo pipefail

cd /home/user

DATASET="${1:-kodak24}"
QUALITY="${2:-60}"

case "$DATASET" in
    kodak24) DATA_DIR="/home/user/data/downloads/kodak24" ;;
    *) DATA_DIR="/home/user/data/downloads/$DATASET" ;;
esac

OUTPUT_DIR="/home/user/data/baseline/jpeg_q${QUALITY}/${DATASET}"
mkdir -p "$OUTPUT_DIR"

python3 /home/user/baseline/jpeg.py \
    --input-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --quality "$QUALITY"

BPP="$(cat "$OUTPUT_DIR/bpp.txt")"
bash /home/user/scripts/evaluate.sh "${DATASET}_jpeg_baseline" "$DATA_DIR" "$OUTPUT_DIR" "/home/user/scoring/scores.json" 512 256 1000 1 1 "$BPP"
