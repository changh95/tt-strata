#!/usr/bin/env bash
# Download and verify the ISTA-DASLab Qwen3.8-Flash-Next Q2_0 pack (M0 Stage E).
# Revision, sizes and SHA-256 are the ones Strata pins (setup.py:98 and 390-393). Resumable (curl -C -); refuses to start with less than 75 GB free.
# The vision reader (mmproj) is not downloaded. Output stays outside the repo and is never pushed.
#   tt/tools/fetch_pack.sh [DEST_DIR]
set -euo pipefail
DEST="${1:-${STRATA_DATA:-$(cd "$(dirname "$0")/../../.." && pwd)/strata-data}/packs/ista-qwen3.8-flash-next-gsq-rco}"
REPO="ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
REV="ed59f92082b1e93c0e96d60a8b11aab089b52f09"
NAMES=("Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf" "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf")
SIZES=(37623740192 28800138432)
SHAS=("69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720" "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113")

mkdir -p "$DEST"
avail=$(df -B1 --output=avail "$DEST" | tail -1)
[ "$avail" -ge 75000000000 ] || { echo "only $((avail / 1000000000)) GB free; need 75 GB"; exit 1; }

for i in 0 1; do
  f="$DEST/${NAMES[$i]}"
  have=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$have" -ne "${SIZES[$i]}" ]; then
    echo "downloading ${NAMES[$i]} (have $have of ${SIZES[$i]} bytes)"
    curl -L --fail --retry 5 --retry-delay 10 -C - -sS -o "$f" "https://huggingface.co/$REPO/resolve/$REV/Q2_0/${NAMES[$i]}"
  fi
  [ "$(stat -c %s "$f")" -eq "${SIZES[$i]}" ] || { echo "size mismatch for ${NAMES[$i]}"; exit 1; }
  echo "hashing ${NAMES[$i]}"
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "${SHAS[$i]}" ] || { echo "SHA-256 mismatch for ${NAMES[$i]}: $got"; exit 1; }
  echo "ok ${NAMES[$i]}"
done
echo "pack verified in $DEST"
