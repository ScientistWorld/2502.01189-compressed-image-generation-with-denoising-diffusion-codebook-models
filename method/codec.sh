#!/bin/bash
# Codec entrypoint called by the gym's evaluators (scripts/evaluate_{train,test}.sh):
#
#   bash method/codec.sh encode <input_dir> <bitstream_dir> <budget_bytes>
#   bash method/codec.sh decode <bitstream_dir> <output_dir> <budget_bytes>
#
# encode: read every <name>.png (512x512 RGB) and write <name>.bin; the mean
#         .bin size must not exceed <budget_bytes>. Write nothing else anywhere.
# decode: read every <name>.bin and write <name>.png (512x512 RGB). The decoder
#         sees only the .bin bytes (renamed) and the fixed public resources.
#
# This implementation is the paper's DDCM codec (method/codec.py).
set -euo pipefail
exec python3 /home/user/method/codec.py "$@"
