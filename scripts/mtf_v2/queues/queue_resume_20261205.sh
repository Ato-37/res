#!/bin/bash
# Same frozen experiment queue after user-requested stop; a single GPU runner.
set -euo pipefail
cd "$HOME/res_mtf_local"
py=$HOME/external/mtf-venv/bin/python
o=$HOME/external/mtf_v2/outputs
d=$o/order_swap_20261204
stamp=$(date +%Y%m%d_%H%M%S)
old=$d/token_drop_20261204_231907.jsonl
new=$d/token_drop_resume_$stamp.jsonl
if "$py" scripts/mtf_v2/run_video_token_drop.py --task 'Action Antonym' --skip 120 --n 8 --reps 3 --parity-atol 1e9 --done-from "$old" --out "$new" > "$d/token_drop_resume_$stamp.log" 2>&1 &&
  "$py" scripts/mtf_v2/merge_token_drop_shards.py --inputs "$old,$new" --out "$d/token_drop_complete_$stamp.jsonl" > "$d/token_drop_validation_$stamp.log" 2>&1 &&
  "$py" scripts/mtf_v2/analyze_token_drop.py "$d/token_drop_complete_$stamp.jsonl" > "$d/token_drop_summary_$stamp.json"; then
  echo TOKEN_DROP_COMPLETE
else
  echo 'Token-drop stopped: preserve failure and original thresholds; next independent head-count experiment follows.'
fi
h=$o/head_count_20261204
mkdir -p "$h"
prev=$(ls "$h"/sweep_*.jsonl 2>/dev/null | paste -sd, -) || prev=""
# At this restart no sweep shards exist. Refuse to skip post-resume validation if that changes.
if [ -n "$prev" ]; then echo 'Existing head-count shards require validated merge; refusing overwrite.'; exit 3; fi
"$py" scripts/mtf_v2/flow_head_char.py --mode knock --ks 4,5,6,7,8,9,10 --select "$o/loo_select_AA_q2l_20261129.json" --task 'Action Antonym' --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --out "$h/sweep_$stamp.jsonl" > "$h/sweep_$stamp.log" 2>&1
"$py" scripts/mtf_v2/analyze_head_count.py --old "$o/hc_knock_AA_q2l_20261130.jsonl" --new "$h/sweep_$stamp.jsonl" --out "$h/summary.json" > "$h/analyze.log" 2>&1
echo ALL_DONE
