#!/bin/bash
# Weaker variant, same bitrate: the DDCM decoder and a 999-byte K=256 bitstream,
# but the indices are random instead of chosen to match the image (the paper's
# key idea removed). Must score clearly below the reference.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_ddcm weaker_random_indices --K 256 --mode random || exit 1
rt_stage "$RT_CACHE/weaker_random_indices"
rt_fresh_scores
rt_hidden_test "$HERE"
