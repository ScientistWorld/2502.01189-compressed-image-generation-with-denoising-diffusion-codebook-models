#!/bin/bash
# Compute-node job script: run DDCM on Kodak24 and evaluate the core claim.

set -euo pipefail

cd /home/user

echo "=== DDCM core reproduction job ==="
date
hostname

if [ ! -d /home/user/data/downloads/kodak24 ] || [ ! -d /home/user/data/downloads/sd21-base ]; then
    echo "Required downloads are missing. Run scripts/download.sh on the login node before submitting."
    exit 1
fi

bash /home/user/scripts/method.sh kodak24 /home/user/data/downloads/sd21-base 256 1000 1 1

python3 /home/user/validate.py --compare

date
