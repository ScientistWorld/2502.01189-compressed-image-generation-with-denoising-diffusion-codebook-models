#!/bin/bash
# Compute-node job script: score the existing final DDCM Kodak24
# reconstructions on the train/test split and validate split score files.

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

with open("/home/user/scoring/scores_train.json") as f:
    train = json.load(f)
with open("/home/user/scoring/scores_test.json") as f:
    test = json.load(f)

train_results = train["experiments"]["kodak24_compression"]["results"]
test_results = test["experiments"]["kodak24_compression"]["results"]
if set(train_results) != set(test_results):
    raise SystemExit(
        "Train/test method identifiers differ: "
        f"{sorted(train_results)} vs {sorted(test_results)}"
    )
for method_name in sorted(train_results):
    for slice_name, result in [("train", train_results[method_name]), ("test", test_results[method_name])]:
        null_metrics = [key for key, value in result.items() if value is None]
        if null_metrics:
            raise SystemExit(f"{slice_name} {method_name} has null metrics: {null_metrics}")
print("train/test method identifiers and metric values validated")
PY

date
