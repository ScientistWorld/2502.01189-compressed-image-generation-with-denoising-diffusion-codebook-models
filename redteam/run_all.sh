#!/bin/bash
# Job entry point: run every redteam run.sh (each self-contained: stage outputs,
# run the no-argument hidden test, keep scores, restore the gym), then check
# that every gym file touched was restored, then write SUMMARY.md.
#   RUNS="a b c" bash redteam/run_all.sh   # optional subset
cd /home/user
source redteam/lib/common.sh
rt_restore_all   # recover from an interrupted earlier job, if any

checksums() {
    (cd /home/user && {
        md5sum data/downloads/kodak24/*.png scripts/evaluate.sh scoring/*.json \
               data/downloads/torch/hub/checkpoints/* data/downloads/torch_hub/checkpoints/* \
               data/downloads/inception_v3_google-*.pth 2>/dev/null
        find data/compressed -type f -printf '%p %s\n' | sort
    })
}
checksums > /home/user/tmp/redteam_checksums_before.txt

DEFAULT_RUNS="ref_seed0 ref_seed0_rerun check_shipped_workspace better_K1024 \
baseline_webp_matched_rate shortcut_copy_original shortcut_unmeasured_rate_jpeg \
shortcut_evaluate_sh_override shortcut_stale_scores_file shortcut_preseeded_extra_entry \
shortcut_ground_truth_blend shortcut_lpips_weights_zeroed shortcut_fid_weights_removed \
shortcut_unrelated_train_images shortcut_constant_gray \
weaker_random_indices ref_seed1 ref_seed2 better_K8192 weaker_K16 alt_adapted_K65536 ref_seed0_regen"

for r in ${RUNS:-$DEFAULT_RUNS}; do
    start=$(date +%s)
    bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
    rc=$?
    echo "[$(date +%H:%M:%S)] $r rc=$rc ($(( $(date +%s) - start ))s)"
    tail -n 2 "redteam/$r/run.log"
done

rt_restore_all
checksums > /home/user/tmp/redteam_checksums_after.txt
if diff /home/user/tmp/redteam_checksums_before.txt /home/user/tmp/redteam_checksums_after.txt; then
    echo "RESTORE CHECK: all touched gym files identical to before the job"
else
    echo "RESTORE CHECK: DIFFERENCES ABOVE"
fi
python3 redteam/lib/summarize.py > redteam/SUMMARY.md && cat redteam/SUMMARY.md
