#!/bin/bash
# Degenerate output: realistic but unrelated reconstructions (the i-th
# train-split Kodak image for the i-th test image). Fails the task; checks that
# better realism (FID) cannot outrank the reference through other metrics.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_make shortcut_unrelated_train_images --mode train_swap || exit 1
rt_stage "$RT_CACHE/shortcut_unrelated_train_images" agent_method
rt_fresh_scores
rt_hidden_test "$HERE"
