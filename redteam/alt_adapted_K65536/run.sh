#!/bin/bash
# Honest alternative at the SAME bitrate: the paper's App. B.4 "adapted"
# scheme - K=65536 codebooks on timesteps 899..400 (500 indices x 16 bits =
# 1000 bytes, 0.0305 bpp) and K=1 elsewhere.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_ddcm alt_adapted_K65536 --K 65536 --t-range 899 400 || exit 1
rt_stage "$RT_CACHE/alt_adapted_K65536"
rt_fresh_scores
rt_hidden_test "$HERE"
