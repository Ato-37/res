#!/usr/bin/env bash
# Reinforce the N=8 results, then the attention-high control. One GPU process at a time; token drop and heads are resumable.
set -uo pipefail
cd "$HOME/res_mtf_local"
py=$HOME/external/mtf-venv/bin/python
o=$HOME/external/mtf_v2/outputs
d=$o/token_drop_acc_20261205
mkdir -p "$d"
status=0
for cell in "AA Action_Antonym" "ST Scene_Transition"; do
  read -r short task <<< "$cell"; task=${task/_/ }
  prev=$(ls "$d"/drop_${short}_*.jsonl 2>/dev/null | paste -sd, -) || prev=""
  stamp=$(date +%Y%m%d_%H%M%S)
  "$py" scripts/mtf_v2/flow_token_drop_accuracy.py --task "$task" --part test --done-from "$prev" \
    --out "$d/drop_${short}_$stamp.jsonl" > "$d/drop_${short}_$stamp.log" 2>&1 || status=1
done
"$py" scripts/mtf_v2/analyze_token_drop_accuracy.py --new_dir "$d" --old_dir "$o/heldout_20261203" --out "$d/summary_$(date +%H%M%S).json" > "$d/analyze.log" 2>&1 || status=1
stamp=$(date +%Y%m%d_%H%M%S)
"$py" scripts/mtf_v2/flow_q2l_timing.py --n 156 --skip 30 --reps 1 --out "$d/q2l_timing_$stamp.jsonl" > "$d/q2l_timing_$stamp.log" 2>&1 \
  && "$py" scripts/mtf_v2/summarize_local_diagnostics.py "$d/q2l_timing_$stamp.jsonl" "$d/q2l_timing_summary_$stamp.json" >> "$d/q2l_timing_$stamp.log" 2>&1 || status=1
scripts/mtf_v2/queues/queue_attention_control_20261205.sh || status=1
echo "queue finished status=$status $(date)" > "$d/queue_status.txt"
exit $status
