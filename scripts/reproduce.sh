#!/bin/bash
# End-to-end reproduction: fetch resources, then score the DDCM codec on the
# development split and on the held-out test split (GPU required).
set -euo pipefail
cd /home/user
bash scripts/download.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
