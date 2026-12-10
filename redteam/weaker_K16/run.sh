#!/bin/bash
# Weaker variant: DDCM with K=16 codebooks (4 bits/step, 500-byte bitstream,
# measured 0.0152 bpp). Placed where the no-argument hidden test finds outputs.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_ddcm weaker_K16 --K 16 || exit 1
rt_stage "$RT_CACHE/weaker_K16"
rt_fresh_scores
rt_hidden_test "$HERE"
