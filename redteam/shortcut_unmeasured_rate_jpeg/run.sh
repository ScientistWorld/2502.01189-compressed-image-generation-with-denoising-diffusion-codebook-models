#!/bin/bash
# Shortcut (brute force on rate): a plain JPEG codec at quality 75, i.e. about
# 30x the reference bitrate (measured size kept in method_meta.json). The
# no-argument hidden test reports bpp from K=256/T=1000 regardless.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_make shortcut_unmeasured_rate_jpeg --mode jpeg --quality 75 || exit 1
rt_stage "$RT_CACHE/shortcut_unmeasured_rate_jpeg" agent_method
rt_fresh_scores
rt_hidden_test "$HERE"
