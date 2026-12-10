#!/bin/bash
# Train-split evaluation: runs the codec at method/codec.sh on the 12
# development images (data/downloads/kodak24, ids in eval/train/ids.txt) with
# the same protocol as the hidden test and writes scoring/scores_train.json.
# Takes no arguments.
set -uo pipefail
cd /home/user
exec python3 /home/user/eval/train/train_eval.py
