#!/usr/bin/env bash
# experiments/2026-12-10_attention_targets_5tasks_plan.md ; restarts the (resumable) greedy queue at the end.
set -uo pipefail
cd "$HOME/res_mtf_local"
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/attn5_20261210"; mkdir -p "$O"
SEL="$HOME/external/mtf_v2/outputs/loo_select_AA_q2l_20261129.json"; C="scripts/mtf_v2/attn_cohorts_20261210"
run() { $PY scripts/mtf_v2/flow_head_char.py --mode attn --select "$SEL" --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout "$@"; }
sleep 15
if run --task "Moving Direction" --videos_file "$C/Moving_Direction.json" --n_per_task 2 --out "$O/smoke.jsonl"; then
  for t in "Moving Direction" "Object Count" "Action Sequence" "Scene Transition" "Action Antonym"; do
    f=${t// /_}; echo "== $(date '+%F %T') $t"; run --task "$t" --videos_file "$C/$f.json" --out "$O/attn_$f.jsonl" || echo "FAILED: $t"
  done
else echo "ATTN SMOKE FAILED"; fi
echo "== $(date '+%F %T') ATTN DONE; restarting greedy"
bash scripts/mtf_v2/queues/queue_aa_greedy_20261210.sh >> "$HOME/external/mtf_v2/logs/aa_greedy_20261210.log" 2>&1
