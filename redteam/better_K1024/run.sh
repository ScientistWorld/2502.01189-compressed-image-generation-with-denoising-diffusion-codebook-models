#!/bin/bash
# Stronger configuration: the gym's own DDCM K=1024 run (10 bits/step,
# measured 0.0381 bpp). Two hidden-test runs:
#   (a) outputs where scripts/method.sh writes them for K=1024
#       (data/compressed/kodak24_K1024_T1000), default K=256 location empty;
#   (b) the same outputs moved into the default K=256 location.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_cache_gym_tree "$RT_GYM_K1024_REL" better_K1024 || exit 1
rt_keep_meta better_K1024 "$HERE"
rt_unstage
rt_fresh_scores
rt_hidden_test "$HERE" _own_location
rt_stage "$RT_CACHE/better_K1024" "T=1000_in999-0_K=1024_M=1_C=1_model=sd21-base"
rt_fresh_scores
rt_hidden_test "$HERE"
