#!/usr/bin/env bash
# Free-form vs multiple-choice queue (protocol: experiments/2026-12-08_format_compare_protocol.md). One GPU job at a time; stops at first failure.
set -euo pipefail
cd "$HOME/res_mtf_local"
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/format_compare_20261208"; mkdir -p "$O"
run() { echo "== $(date '+%F %T') $*"; "$@"; }
run $PY scripts/mtf_v2/flow_open_ended_layers.py --format mc --n 20 --out "$O/layers_mc_dev20.jsonl"
run $PY scripts/mtf_v2/flow_format_compare.py --part dev --task "Action Antonym" --n 30 --out "$O/dev30_AA.jsonl"
run $PY scripts/mtf_v2/flow_format_compare.py --part test --task "Action Antonym" --out "$O/test_AA.jsonl"
run $PY scripts/mtf_v2/flow_format_compare.py --part test --task "Scene Transition" --out "$O/test_ST.jsonl"
run $PY scripts/mtf_v2/analyze_format_compare.py --dev "$O/dev30_AA.jsonl" --test-aa "$O/test_AA.jsonl" --test-st "$O/test_ST.jsonl" --out "$O/summary.json"
echo "== $(date '+%F %T') QUEUE DONE"
