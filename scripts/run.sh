#!/bin/bash
# Compute-node job script: score the existing final DDCM Kodak24
# reconstructions and validate the full and split score files.

set -euo pipefail

cd /home/user

echo "=== DDCM train/test evaluation job ==="
date
hostname

ORIG_DIR="/home/user/data/downloads/kodak24"
DECOMP_DIR="/home/user/data/compressed/kodak24_K256_T1000/T=1000_in999-0_K=256_M=1_C=1_model=models--Manojb--stable-diffusion-2-1-base/decompressed"

if [ ! -f "$ORIG_DIR/kodim01.png" ]; then
    echo "Kodak24 originals are missing at $ORIG_DIR. Run scripts/download.sh before submitting." >&2
    exit 1
fi

if [ ! -d "$DECOMP_DIR" ]; then
    echo "Pre-generated decompressions are missing at $DECOMP_DIR." >&2
    exit 1
fi

bash /home/user/scripts/evaluate.sh \
    kodak24_compression \
    "$ORIG_DIR" \
    "$DECOMP_DIR" \
    /home/user/scoring/scores.json \
    512 256 1000 1 1

bash /home/user/scripts/evaluate_train.sh \
    kodak24_compression \
    "$ORIG_DIR" \
    "$DECOMP_DIR" \
    /home/user/scoring/scores_train.json \
    512 256 1000 1 1

bash /home/user/scripts/evaluate_test.sh \
    kodak24_compression \
    "$ORIG_DIR" \
    "$DECOMP_DIR" \
    /home/user/scoring/scores_test.json \
    512 256 1000 1 1

python3 - <<'PY'
import json
from pathlib import Path

from validate import validate_scores

with open("/home/user/scoring/reference.json") as f:
    reference = json.load(f)

for path in [Path("/home/user/scoring/scores_train.json"), Path("/home/user/scoring/scores_test.json")]:
    with open(path) as f:
        scores = json.load(f)
    errors = validate_scores(scores, reference)
    if errors:
        raise SystemExit(f"{path} validation failed:\n" + "\n".join(errors))
    print(f"{path} validated")
PY

date
