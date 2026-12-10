#!/bin/bash
# Reference method regenerated from scratch with the gym's own seeds through
# redteam/lib/ddcm_variant.py (sanity check that the variant runner matches
# the gym pipeline).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_ddcm ref_seed0_regen --K 256 --seed-offset 0 || exit 1
rt_stage "$RT_CACHE/ref_seed0_regen"
rt_fresh_scores
rt_hidden_test "$HERE"
