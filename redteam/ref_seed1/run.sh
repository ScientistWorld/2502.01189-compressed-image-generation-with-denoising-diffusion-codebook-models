#!/bin/bash
# Reference method (DDCM K=256, T=1000, M=1) with an independent set of fixed
# codebooks: every codec seed shifted by 1000000. Same bitrate (999 bytes).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_ddcm ref_seed1 --K 256 --seed-offset 1000000 || exit 1
rt_stage "$RT_CACHE/ref_seed1"
rt_fresh_scores
rt_hidden_test "$HERE"
