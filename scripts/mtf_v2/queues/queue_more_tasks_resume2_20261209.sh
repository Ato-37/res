#!/usr/bin/env bash
# Second resume after the machine restart (~07:00, 2026-12-09) stopped queue_more_tasks_resume_20261209.sh at MD 106/108.
# Same protocol (experiments/2026-12-08_more_tasks_protocol.md). OC is complete in two shards; MD continues into a new shard; AS runs in full.
set -euo pipefail
cd "$HOME/res_mtf_local"
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/more_tasks_20261208"
D="$HOME/external/mtf_v2/outputs/format_compare_20261208/dev30_AA.jsonl"
run() { echo "== $(date '+%F %T') $*"; "$@"; }
S=scripts/mtf_v2/flow_format_compare_tasks.py
run $PY $S --part test --task "Moving Direction" --done_from "$O/test_MD.jsonl" --out "$O/test_MD_resume_20261209.jsonl"
run $PY $S --part test --task "Action Sequence" --out "$O/test_AS.jsonl"
run $PY scripts/mtf_v2/analyze_format_compare_tasks.py --dev "$D" --files "$O/test_AS.jsonl" "$O/test_MD.jsonl,$O/test_MD_resume_20261209.jsonl" "$O/test_OC.jsonl,$O/test_OC_resume_20261209.jsonl" --out "$O/summary.json"
echo "== $(date '+%F %T') QUEUE DONE"
