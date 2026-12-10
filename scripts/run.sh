#!/bin/bash
# Compute-node job script: extend the DDCM Kodak24 rate sweep with a
# K=2048/T=1000 run, then validate the active score contract.

set -euo pipefail

cd /home/user

echo "=== DDCM Kodak24 K=2048 exploratory run ==="
date
hostname

ORIG_DIR="/home/user/data/downloads/kodak24"
MODEL_DIR="/home/user/data/downloads/sd21-base"

if [ ! -f "$ORIG_DIR/kodim01.png" ]; then
    echo "Kodak24 originals are missing at $ORIG_DIR. Run scripts/download.sh before submitting." >&2
    exit 1
fi

if [ ! -f "$MODEL_DIR/model_index.json" ]; then
    echo "SD 2.1 model is missing at $MODEL_DIR. Run scripts/download.sh before submitting." >&2
    exit 1
fi

bash /home/user/scripts/method.sh kodak24 "$MODEL_DIR" 2048 1000 1 1

python3 /home/user/validate.py --compare

date
