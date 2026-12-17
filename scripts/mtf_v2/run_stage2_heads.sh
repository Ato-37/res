#!/usr/bin/env bash
# Stage 2 queue: dev then test (same frozen head sets). Safe to relaunch after a reboot (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/stage2_heads_20261217; PY=~/external/mtf-venv/bin/python
for part in dev test; do
  out=$O/$part.jsonl; r=(); [ -f "$out" ] && r=(--resume)
  echo "== $part $(date)"
  $PY -u scripts/mtf_v2/flow_heads.py --mode eval --part $part --sets $O/sets.json --beta 1.0 --out "$out" "${r[@]}"
done
echo "== finished $(date)"
