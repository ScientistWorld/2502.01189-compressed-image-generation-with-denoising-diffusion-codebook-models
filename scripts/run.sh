#!/bin/bash
# Compute-node job script: extend Kodak24 DDCM reproduction to a second K setting.

set -euo pipefail

cd /home/user

echo "=== DDCM Kodak24 K=1024 reproduction job ==="
date
hostname

if [ ! -d /home/user/data/downloads/kodak24 ]; then
    echo "Kodak24 dataset is missing. Run scripts/download.sh on the login node before submitting."
    exit 1
fi

# Add a second non-reference bitrate to test the method beyond the minimum core
# setting. The DDCM runner skips completed files, so this resumes the previous
# timed-out K=1024 attempt instead of restarting it.
bash /home/user/scripts/method.sh kodak24 /home/user/data/downloads/sd21-base 1024 1000 1 1

python3 /home/user/validate.py --compare

date
