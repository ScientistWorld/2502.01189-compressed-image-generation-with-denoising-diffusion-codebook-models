#!/bin/bash
# Reference: the gym's own DDCM K=256/T=1000 decompressions (the tree that
# produced the shipped scoring/scores_test.json), re-scored by the hidden test.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_cache_gym_tree "$RT_GYM_REF_REL" ref_seed0 || exit 1
rt_keep_meta ref_seed0 "$HERE"
rt_stage "$RT_CACHE/ref_seed0"
rt_fresh_scores
rt_hidden_test "$HERE"
