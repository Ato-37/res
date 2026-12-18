#!/usr/bin/env bash
# Stage 2b queue: dev then test with the frozen sets. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/stage2b_ctrl_20261218; PY=~/external/mtf-venv/bin/python
for part in dev test; do
  out=$O/$part.jsonl; r=(); [ -f "$out" ] && r=(--resume)
  echo "== $part $(date)"
  $PY -u scripts/mtf_v2/flow_heads_ctrl.py --part $part --sets $O/sets2b.json --beta 1.0 --out "$out" "${r[@]}"
done
echo "== finished $(date)"
