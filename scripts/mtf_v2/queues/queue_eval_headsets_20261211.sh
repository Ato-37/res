#!/usr/bin/env bash
# Held-out evaluation of AA10' / AA10g (protocol 2026-12-10 + addendum 2026-12-11). Resumable.
set -uo pipefail
cd "$HOME/res_mtf_local"
O="$HOME/external/mtf_v2/outputs/eval_headsets_20261211"; mkdir -p "$O"
echo "== $(date '+%F %T') EVAL START"
"$HOME/external/mtf-venv/bin/python" -u scripts/mtf_v2/flow_eval_headsets_20261211.py --out "$O/run.jsonl" --resume || { echo "== $(date '+%F %T') EVAL FAILED"; exit 1; }
echo "== $(date '+%F %T') EVAL DONE"
