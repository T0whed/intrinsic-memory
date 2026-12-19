#!/usr/bin/env bash
# Download the MIT-licensed source datasets used by build_stream.py.
set -euo pipefail
OUT=${1:-./sources}
mkdir -p "$OUT/mquake" "$OUT/ripple"
for f in MQuAKE-T.json MQuAKE-CF.json; do
  curl -sSfL -o "$OUT/mquake/$f" "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/$f"
done
curl -sSfL -o "$OUT/ripple/recent.json" "https://raw.githubusercontent.com/edenbiran/RippleEdits/main/data/benchmark/recent.json"
echo "Now run: python src/build_stream.py --ripple $OUT/ripple --mquake $OUT/mquake --out ./data"
