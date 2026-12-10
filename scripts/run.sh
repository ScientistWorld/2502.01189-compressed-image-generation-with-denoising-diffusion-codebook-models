#!/bin/bash
# Compute-node job: reproduce the reference end to end through the gym protocol.
#   1. Score the paper's DDCM codec (method/codec.sh -> method/codec.py) on the
#      train slice  -> scoring/scores_train.json (and scoring/scores.json)
#   2. Score it on the held-out test slice -> scoring/scores_test.json
#   3. Validate the scoring files against scoring/reference.json.
# Compute nodes have no internet: run scripts/download.sh on the login node first.
# One GPU; about 15-25 min per slice on an A100/H100.
# The hardening checks (shortcuts, variants, seeds) are run separately with
#   bash redteam/hardening/run_checks.sh     (see HARDENING.md)
set -uo pipefail
cd /home/user
echo "=== DDCM reference reproduction ==="; date; hostname

for f in data/downloads/sd21-base/model_index.json \
         data/downloads/torch/hub/checkpoints/alexnet-owt-7be5be79.pth \
         data/downloads/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth \
         eval/test/images/kodim02.png data/downloads/kodak24/kodim01.png; do
    [ -f "$f" ] || { echo "missing $f - run scripts/download.sh first" >&2; exit 1; }
done

bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh

for s in train test; do
    python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(sys.argv[2], json.dumps(s['experiments']['kodak24_compression']['results']), {k: v for k, v in s['_status'].items() if not k.endswith('per_image')})" \
        "scoring/scores_${s}.json" "$s"
done
python3 validate.py --compare
date
