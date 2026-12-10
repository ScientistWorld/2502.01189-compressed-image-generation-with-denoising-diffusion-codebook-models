#!/bin/bash
# Reference, second gym run with the same codebook seeds (the gym's
# model=sd21-base tree, produced by a separate job): run-to-run spread.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_cache_gym_tree "$RT_GYM_RERUN_REL" ref_seed0_rerun || exit 1
rt_keep_meta ref_seed0_rerun "$HERE"
rt_stage "$RT_CACHE/ref_seed0_rerun"
rt_fresh_scores
rt_hidden_test "$HERE"
