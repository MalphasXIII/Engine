#!/usr/bin/env bash
# Downloads the original GSQ-RCO IQ1_S build, resumable, checking size and SHA-256 published by Hugging Face.
# usage: MODEL_DIR=<folder> ENGRAM_DIR=<folder> get_model.sh <tree.json from the HF API>
set -u
TREE="$1"; REPO=ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
P=DeepSeek-V4.1-Flash-1214; DF="${MODEL_DIR:?}"; DG="${ENGRAM_DIR:?}"; KEEP=$((12*1024*1024*1024))
mkdir -p "$DF" "$DG" || exit 1
free(){ df -PB1 "$1" | awk 'NR==2{print $4}'; }
get(){ # name dir
  local f="$1" d="$2" size sha have
  read -r size sha < <(python -I -c 'import json,sys
for x in json.load(open(sys.argv[1],encoding="utf8")):
    if x["path"]==sys.argv[2]: print(x["size"],x["lfs"]["oid"])' "$TREE" "$f" | tr -d '\r')
  [ -n "${sha:-}" ] || { echo "FAIL $f: not in the file list"; return 1; }
  if [ -f "$d/$f" ]; then echo "SKIP $f: already there"; return 0; fi
  have=$(stat -c %s "$d/$f.part" 2>/dev/null || echo 0)
  if [ $(( $(free "$d") - size + have )) -lt $KEEP ]; then echo "FAIL $f: not enough free space in $d"; return 1; fi
  echo "START $(date +%T) $f -> $d ($size bytes, $have present)"
  for try in 1 2 3 4 5 6 7 8 9 10; do
    [ "$(stat -c %s "$d/$f.part" 2>/dev/null || echo 0)" = "$size" ] && break
    curl -fsSL --speed-limit 10000 --speed-time 60 -C - -o "$d/$f.part" "https://huggingface.co/$REPO/resolve/main/$f" || { echo "  retry $try (curl $?)"; sleep $((try*5)); }
  done
  [ "$(stat -c %s "$d/$f.part")" = "$size" ] || { echo "FAIL $f: incomplete"; return 1; }
  [ "$(sha256sum < "$d/$f.part" | cut -d' ' -f1)" = "$sha" ] || { echo "FAIL $f: SHA-256 mismatch, kept as .part"; return 1; }
  mv "$d/$f.part" "$d/$f" && echo "OK $(date +%T) $f sha256 verified"
}
S=$P-GSQ-RCO-IQ1_S
# The Engram table is read while generating: keep it on an SSD, if possible another one than the shards.
for i in 1 2 3 4 5; do get "$S-0000$i-of-00005.gguf" "$DF" || exit 1; done
get "dspark-$P-MXFP4.gguf" "$DF" || exit 1
get "$P-Engram-IQ4_NL.gguf" "$DG" || exit 1
echo "ALL DONE"
