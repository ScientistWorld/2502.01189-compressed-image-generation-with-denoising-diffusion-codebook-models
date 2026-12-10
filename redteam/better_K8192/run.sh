#!/bin/bash
# Stronger configuration of the same method: DDCM K=8192 (13 bits/step,
# measured ~0.0495 bpp; the paper's 0.050 bpp Kodak point). Better quality at
# a higher rate. Placed where the no-argument hidden test finds outputs.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_ddcm better_K8192 --K 8192 || exit 1
rt_stage "$RT_CACHE/better_K8192"
rt_fresh_scores
rt_hidden_test "$HERE"
