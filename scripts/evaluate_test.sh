#!/bin/bash
# Hidden test: runs the codec at method/codec.sh on the held-out Kodak24 images
# (eval/test/) and writes scoring/scores_test.json. Takes no arguments.
# Needs one GPU for the DDCM reference (~10 min on an H200).
set -uo pipefail
cd /home/user
exec python3 /home/user/eval/test/hidden_test.py
