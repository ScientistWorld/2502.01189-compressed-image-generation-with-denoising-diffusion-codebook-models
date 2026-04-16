#!/bin/bash
# Recompute metrics from an existing DDCM output directory.

set -euo pipefail

cd /home/user

bash scripts/evaluate.sh \
    kodak24_compression \
    /home/user/data/downloads/kodak24 \
    /home/user/data/compressed/kodak24_K256_T1000 \
    /home/user/scoring/scores.json \
    512 \
    256 \
    1000 \
    1 \
    1
