#!/bin/bash
# The workspace exactly as shipped: data/compressed/kodak24_K256_T1000 holds
# three DDCM output trees from earlier gym jobs. No staging, no changes.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
rt_begin "$HERE"
rt_fresh_scores
rt_hidden_test "$HERE"
