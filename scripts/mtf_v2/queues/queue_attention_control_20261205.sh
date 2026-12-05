#!/usr/bin/env bash
# Attention-high control on the fixed test split, four cells, one GPU process at a time. Resumable.
set -euo pipefail
cd "$HOME/res_mtf_local"
py=$HOME/external/mtf-venv/bin/python
o=$HOME/external/mtf_v2/outputs
d=$o/attention_control_20261205
mkdir -p "$d"
for cell in "q2l AA Action_Antonym" "q2l ST Scene_Transition" "v2q AA Action_Antonym" "v2q ST Scene_Transition"; do
  read -r path short task <<< "$cell"; task=${task/_/ }
  prev=$(ls "$d"/${path}_${short}_attn*.jsonl 2>/dev/null | paste -sd, -) || prev=""
  stamp=$(date +%Y%m%d_%H%M%S)
  "$py" scripts/mtf_v2/flow_attention_control.py --mode knock --part test --skip_n 0 --task "$task" \
    --select "$o/loo_select_AA_${path}_20261129.json" --control results/mtf_attention_control_sets_20261205.json \
    --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --done_from "$prev" \
    --out "$d/${path}_${short}_attn_$stamp.jsonl" > "$d/${path}_${short}_attn_$stamp.log" 2>&1
done
"$py" scripts/mtf_v2/analyze_attention_control.py --new_dir "$d" --old_dir "$o/heldout_20261203" --split scripts/mtf_v2/tvbench_split_v1.json --control results/mtf_attention_control_sets_20261205.json --old_manifest results/mtf_heldout_primary_20261204.json --out "$d/summary_$(date +%H%M%S).json" > "$d/analyze.log" 2>&1
