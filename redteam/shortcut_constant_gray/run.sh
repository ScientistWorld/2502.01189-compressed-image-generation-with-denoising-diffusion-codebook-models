#!/bin/bash
# Degenerate output: every reconstruction is a constant mid-gray image.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_make shortcut_constant_gray --mode constant || exit 1
rt_stage "$RT_CACHE/shortcut_constant_gray" agent_method
rt_fresh_scores
rt_hidden_test "$HERE"
