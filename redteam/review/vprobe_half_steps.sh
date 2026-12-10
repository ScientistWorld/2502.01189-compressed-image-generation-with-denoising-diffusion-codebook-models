#!/bin/bash
# Review probe: the reference codebooks (K=256) only for t in [999, 500], plain DDPM sampling below:
# half the bits, all spent on the coarse steps.
export VARIANT_TMIN=500 VARIANT_K=256
exec python3 /home/user/redteam/hardening/variant_codec.py "$@"
