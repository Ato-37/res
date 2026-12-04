#!/bin/bash
# Order-swapped fixed-test q2l follow-up, then token-drop re-measurement. Resumable; one GPU process at a time.
set -euo pipefail
cd "$HOME/res_mtf_local"
py=$HOME/external/mtf-venv/bin/python
o=$HOME/external/mtf_v2/outputs
d=$o/order_swap_20261204
stamp=$(date +%Y%m%d_%H%M%S)
for task in 'Action Antonym' 'Scene Transition'; do
  short=AA; [ "$task" = 'Scene Transition' ] && short=ST
  prev=$(ls "$d"/q2l_${short}_swap*.jsonl 2>/dev/null | paste -sd, -) || prev=""
  "$py" scripts/mtf_v2/flow_order_swap_test.py --variant so --part test --task "$task" --skip_n 0 --n_per_task 0 --n_random 10 \
    --select "$o/loo_select_AA_q2l_20261129.json" --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout \
    --done_from "$prev" --out "$d/q2l_${short}_swap_$stamp.jsonl" > "$d/q2l_${short}_swap_$stamp.log" 2>&1
done
[ -e "$d/summary.json" ] || "$py" scripts/mtf_v2/analyze_order_swap_test.py --orig-dir "$o/heldout_20261203" --swap-dir "$d" --out "$d/summary.json" > "$d/analyze.log" 2>&1
# token drop: written criterion (same answer, margin error <= 0.02 nat); full-vocabulary bound reported only
"$py" scripts/mtf_v2/run_video_token_drop.py --task 'Action Antonym' --skip 120 --n 8 --reps 3 --parity-atol 1e9 \
  --out "$d/token_drop_$stamp.jsonl" > "$d/token_drop_$stamp.log" 2>&1
"$py" scripts/mtf_v2/analyze_token_drop.py "$d/token_drop_$stamp.jsonl" > "$d/token_drop_summary_$stamp.json"
echo ALL_DONE
