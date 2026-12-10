#!/bin/bash
# Development evaluation entrypoint: same as scripts/evaluate_train.sh
# (train split, writes scoring/scores_train.json). The hidden test
# (scripts/evaluate_test.sh) does not use this file.
set -uo pipefail
exec bash /home/user/scripts/evaluate_train.sh
