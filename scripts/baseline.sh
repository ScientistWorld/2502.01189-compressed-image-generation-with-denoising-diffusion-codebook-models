#!/bin/bash
# Lightweight JPEG baseline for sanity-checking the compression evaluation.

set -euo pipefail

cd /home/user

DATASET="${1:-kodak24}"
QUALITY="${2:-60}"

case "$DATASET" in
    kodak24) DATA_DIR="/home/user/data/downloads/kodak24" ;;
    *) DATA_DIR="/home/user/data/downloads/$DATASET" ;;
esac

OUTPUT_DIR="/home/user/data/baseline/jpeg_q${QUALITY}/${DATASET}"
mkdir -p "$OUTPUT_DIR"

DATA_DIR="$DATA_DIR" OUTPUT_DIR="$OUTPUT_DIR" QUALITY="$QUALITY" python3 - <<'PYEOF'
import os
from pathlib import Path
from PIL import Image

data_dir = Path(os.environ["DATA_DIR"])
output_dir = Path(os.environ["OUTPUT_DIR"])
quality = int(os.environ["QUALITY"])

for path in sorted(data_dir.glob("*.png")):
    img = Image.open(path).convert("RGB")
    img.save(output_dir / f"{path.stem}_decomp.png", "PNG")
    img.save(output_dir / f"{path.stem}.jpg", "JPEG", quality=quality)
PYEOF

bash /home/user/scripts/evaluate.sh "${DATASET}_jpeg_baseline" "$DATA_DIR" "$OUTPUT_DIR" "/home/user/scoring/scores.json" 512
