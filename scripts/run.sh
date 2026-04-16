#!/bin/bash
# Compute-node job script: evaluate existing DDCM Kodak24 outputs.

set -euo pipefail

cd /home/user

echo "=== DDCM core evaluation job ==="
date
hostname

if [ ! -d /home/user/data/downloads/kodak24 ]; then
    echo "Kodak24 dataset is missing. Run scripts/download.sh on the login node before submitting."
    exit 1
fi

if ! find /home/user/data/compressed/kodak24_K256_T1000 -name '*_decomp.png' -print -quit | grep -q .; then
    echo "Existing decompressed outputs are missing; running the DDCM roundtrip first."
    bash /home/user/scripts/method.sh kodak24 /home/user/data/downloads/sd21-base 256 1000 1 1
else
    bash /home/user/scripts/run_eval_only.sh
fi

python3 /home/user/validate.py --compare

date
