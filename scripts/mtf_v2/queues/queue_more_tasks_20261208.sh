#!/usr/bin/env bash
# Three more TVBench tasks (protocol: experiments/2026-12-08_more_tasks_protocol.md). Waits for the mix job (which itself waits for the format job).
set -euo pipefail
cd "$HOME/res_mtf_local"
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/more_tasks_20261208"; mkdir -p "$O"
D="$HOME/external/mtf_v2/outputs/format_compare_20261208/dev30_AA.jsonl"
while systemctl --user is-active --quiet mtf-mix-dec08 || systemctl --user is-active --quiet mtf-fmt-dec08; do sleep 120; done
run() { echo "== $(date '+%F %T') $*"; "$@"; }
S=scripts/mtf_v2/flow_format_compare_tasks.py
for t in "Object Count:OC" "Moving Direction:MD" "Action Sequence:AS"; do run $PY $S --part test --task "${t%:*}" --n 1 --out "$O/smoke_${t#*:}.jsonl"; done
for t in "Object Count:OC" "Moving Direction:MD" "Action Sequence:AS"; do run $PY $S --part test --task "${t%:*}" --out "$O/test_${t#*:}.jsonl"; done
run $PY scripts/mtf_v2/analyze_format_compare_tasks.py --dev "$D" --files "$O/test_AS.jsonl" "$O/test_MD.jsonl" "$O/test_OC.jsonl" --out "$O/summary.json"
echo "== $(date '+%F %T') QUEUE DONE"
