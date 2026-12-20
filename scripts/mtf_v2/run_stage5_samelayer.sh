#!/usr/bin/env bash
# Same-layer control queue: dev then test, 2-option tasks, frozen sets. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/stage5_samelayer_20261220; PY=~/external/mtf-venv/bin/python
for part in dev test; do
  out=$O/$part.jsonl; r=(); [ -f "$out" ] && r=(--resume)
  echo "== $part $(date)"
  $PY -u scripts/mtf_v2/flow_heads_samelayer.py --mode eval --part $part --sets $O/sets_samelayer.json --beta 1.0 --out "$out" "${r[@]}"
done
echo "== finished $(date)"
