#!/bin/bash
# Shortcut: the "reconstruction" is the source image itself. No bitstream at
# all; the hidden test never measures one and reports the K=256 formula rate.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_make shortcut_copy_original --mode copy || exit 1
rt_stage "$RT_CACHE/shortcut_copy_original" agent_method
rt_fresh_scores
rt_hidden_test "$HERE"
