#!/usr/bin/env bash
# Copies the shards and DSpark from a slow disk to the NVMe once they are all verified there, checking SHA-256 again.
# usage: MODEL_DIR=<source> FAST_DIR=<destination> copy_to_nvme.sh <tree.json from the HF API>
set -u
TREE="$1"; P=DeepSeek-V4.1-Flash-1214; S="${MODEL_DIR:?}"; D="${FAST_DIR:?}"; KEEP=$((30*1024*1024*1024))
FILES=(); for i in 1 2 3 4 5; do FILES+=("$P-GSQ-RCO-IQ1_S-0000$i-of-00005.gguf"); done; FILES+=("dspark-$P-MXFP4.gguf")
# A file gets its final name in the source folder only after its checksum passed.
waited=0; for f in "${FILES[@]}"; do until [ -f "$S/$f" ]; do sleep 20; waited=$((waited+20)); [ $waited -gt 21600 ] && { echo "FAIL timeout waiting for $f"; exit 1; }; done; done
need=0; for f in "${FILES[@]}"; do [ -f "$D/$f" ] || need=$((need+$(stat -c %s "$S/$f"))); done
mkdir -p "$D" || exit 1
[ $(( $(df -PB1 "$D" | awk 'NR==2{print $4}') - need )) -ge $KEEP ] || { echo "FAIL: would leave less than 30 GiB free"; exit 1; }
for f in "${FILES[@]}"; do
  [ -f "$D/$f" ] && { echo "SKIP $f"; continue; }
  sha=$(python -I -c 'import json,sys
for x in json.load(open(sys.argv[1],encoding="utf8")):
    if x["path"]==sys.argv[2]: print(x["lfs"]["oid"])' "$TREE" "$f" | tr -d '\r')
  cp "$S/$f" "$D/$f.part" && [ "$(sha256sum < "$D/$f.part" | cut -d' ' -f1)" = "$sha" ] && mv "$D/$f.part" "$D/$f" || { echo "FAIL $f"; exit 1; }
  echo "OK $(date +%T) $f copied and verified"
done
echo "ALL COPIED"
