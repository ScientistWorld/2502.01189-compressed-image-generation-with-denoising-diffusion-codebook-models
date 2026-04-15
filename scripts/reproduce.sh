#!/bin/bash
# End-to-end reproduction for the core DDCM compression claim.

set -euo pipefail

cd /home/user

bash scripts/download.sh
bash scripts/method.sh kodak24 /home/user/data/downloads/sd21-base 256 1000 1 1
