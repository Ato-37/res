#!/usr/bin/env bash
# Resume of queue_more_tasks_20261208.sh after the user-requested stop (2026-12-09 01:00). Same protocol
# (experiments/2026-12-08_more_tasks_protocol.md). OC continues from the 9 saved videos via --done_from into a new shard;
# MD and AS run in full. Analysis reads OC as two comma-joined shards (loader rejects duplicates; cohort must be complete).
set -euo pipefail
cd "$HOME/res_mtf_local"
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/more_tasks_20261208"
D="$HOME/external/mtf_v2/outputs/format_compare_20261208/dev30_AA.jsonl"
run() { echo "== $(date '+%F %T') $*"; "$@"; }
S=scripts/mtf_v2/flow_format_compare_tasks.py
run $PY $S --part test --task "Object Count" --done_from "$O/test_OC.jsonl" --out "$O/test_OC_resume_20261209.jsonl"
run $PY $S --part test --task "Moving Direction" --out "$O/test_MD.jsonl"
run $PY $S --part test --task "Action Sequence" --out "$O/test_AS.jsonl"
run $PY scripts/mtf_v2/analyze_format_compare_tasks.py --dev "$D" --files "$O/test_AS.jsonl" "$O/test_MD.jsonl" "$O/test_OC.jsonl,$O/test_OC_resume_20261209.jsonl" --out "$O/summary.json"
echo "== $(date '+%F %T') QUEUE DONE"
