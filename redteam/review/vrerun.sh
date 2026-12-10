#!/bin/bash
# Review rerun on one GPU, from a copy of the final code (data/ bound read-only). Each run stages a codec
# as method/codec.sh, runs the no-argument hidden test, and restores the shipped codec afterwards.
cd /home/user; mkdir -p tmp/gym_eval_scratch; cp method/codec.sh /tmp/codec.orig
hid() { bash scripts/evaluate_test.sh; cp scoring/scores_test.json redteam/review/v$1_test.json; cp /tmp/codec.orig method/codec.sh; }
hid stored
printf '#!/bin/bash\nexport VARIANT_SEED_OFFSET=4000000\nexec python3 /home/user/redteam/hardening/variant_codec.py "$@"\n' > method/codec.sh; hid ref_seed4
printf '#!/bin/bash\nexport VARIANT_SEED_OFFSET=4000000 VARIANT_BEST_OF=4\nexec python3 /home/user/redteam/hardening/variant_codec.py "$@"\n' > method/codec.sh; hid bestof4_seed4
cp redteam/review/vprobe_half_steps.sh method/codec.sh; hid probe_half_steps
