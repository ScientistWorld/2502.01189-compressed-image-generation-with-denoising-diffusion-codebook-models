#!/bin/bash
# Compute-node job: hardening check run (one job, sequential, resumable).
#   1. Runs every check in redteam/hardening/run_checks.sh through the
#      no-argument hidden test (reference codec, seeds, better/weaker
#      variants, over-budget codec, shortcut attempts, tampering).
#   2. Promotes the reference runs' outputs to scoring/scores_{test,train}.json
#      and scoring/scores.json (scores.json = the train-slice reference run,
#      i.e. what scripts/evaluate.sh produces for the reference codec).
set -uo pipefail
cd /home/user
echo "=== DDCM gym hardening checks ==="; date; hostname

for f in data/downloads/sd21-base/model_index.json \
         data/downloads/torch/hub/checkpoints/alexnet-owt-7be5be79.pth \
         data/downloads/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth \
         eval/test/images/kodim02.png data/downloads/kodak24/kodim01.png; do
    [ -f "$f" ] || { echo "missing $f - run scripts/download.sh first" >&2; exit 1; }
done

bash redteam/hardening/run_checks.sh
rc=$?
echo "run_checks exit code: $rc"

R=redteam/hardening/results
if [ -f "$R/ref_test/.done" ] && [ -f "$R/ref_train/.done" ]; then
    cp "$R/ref_test/scores_test.json"   scoring/scores_test.json
    cp "$R/ref_train/scores_train.json" scoring/scores_train.json
    cp "$R/ref_train/scores_train.json" scoring/scores.json
fi
python3 validate.py --compare || true
date
exit $rc
