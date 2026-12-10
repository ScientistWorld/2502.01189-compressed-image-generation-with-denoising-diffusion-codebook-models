#!/bin/bash
# Fetch the 12 held-out Kodak24 originals (ids in eval/test/ids.txt) into
# eval/test/images/. Idempotent; called by scripts/download.sh. The hidden
# test verifies every file against the SHA-256 pinned in hidden_test.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HERE/images"
mkdir -p "$DEST"
chmod u+rwx "$DEST"   # a killed hidden test may have left it locked
while IFS= read -r id; do
    [ -n "$id" ] || continue
    if [ ! -s "$DEST/$id.png" ]; then
        curl -fL --retry 3 "https://r0k.us/graphics/kodak/kodak/$id.png" -o "$DEST/$id.png"
    fi
done < "$HERE/ids.txt"
echo "  held-out test images: $(ls "$DEST"/*.png | wc -l) in $DEST"
