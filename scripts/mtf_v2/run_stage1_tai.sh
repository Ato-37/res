#!/usr/bin/env bash
# Stage 1 queue: dev (4 betas) -> pick beta -> test (chosen beta + random direction). Safe to relaunch after a reboot.
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/stage1_tai_20261211; PY=~/external/mtf-venv/bin/python
run() { # run OUT ARGS...
  local out=$1; shift
  local r=(); [ -f "$out" ] && r=(--resume)
  $PY -u scripts/mtf_v2/flow_tai.py --mode eval --profile $O/profile.json --l_src 16 --out "$out" "$@" "${r[@]}"
}
echo "== dev $(date)"
run $O/dev.jsonl --part dev --betas 0.2,0.4,0.7,1.0
[ -f $O/dev_summary.json ] || $PY scripts/mtf_v2/analyze_tai.py --run $O/dev.jsonl --out $O/dev_summary.json
B=$($PY scripts/mtf_v2/analyze_tai.py --run $O/dev.jsonl --select)
echo "== chosen beta $B; test $(date)"
run $O/test.jsonl --part test --betas "$B" --random_beta "$B"
[ -f $O/test_summary.json ] || $PY scripts/mtf_v2/analyze_tai.py --run $O/test.jsonl --out $O/test_summary.json
echo "== finished $(date)"
