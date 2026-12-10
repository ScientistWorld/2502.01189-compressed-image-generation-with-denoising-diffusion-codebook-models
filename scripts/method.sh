#!/bin/bash
# Run the paper's DDCM codec (method/codec.sh) through the gym protocol on the
# development split and print its scores (scoring/scores_train.json).
set -euo pipefail
cd /home/user
bash /home/user/scripts/evaluate_train.sh
python3 -c "import json; print(json.dumps(json.load(open('/home/user/scoring/scores_train.json')), indent=2))"
