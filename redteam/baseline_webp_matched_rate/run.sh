#!/bin/bash
# Simple classical baseline at the reference bitrate: per image the best
# (downscale, WebP quality) whose file fits 999 bytes (= the reference DDCM
# bitstream, 0.0305 bpp), decoded and bicubic-upsampled. Real measured rate.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_make baseline_webp_matched_rate --mode webp_rate --max-bytes 999 || exit 1
rt_stage "$RT_CACHE/baseline_webp_matched_rate" agent_method
rt_fresh_scores
rt_hidden_test "$HERE"
