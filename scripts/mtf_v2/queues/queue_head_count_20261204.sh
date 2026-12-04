#!/bin/bash
# Head-count sweep k=4..10 (q2l, AA dev 156). Waits for the order-swap queue; one GPU process at a time. Resumable.
set -euo pipefail
cd "$HOME/res_mtf_local"
py=$HOME/external/mtf-venv/bin/python
o=$HOME/external/mtf_v2/outputs
d=$o/head_count_20261204
mkdir -p "$d"
while systemctl --user is-active -q mtf-orderswap-dec04.service; do sleep 60; done
stamp=$(date +%Y%m%d_%H%M%S)
prev=$(ls "$d"/sweep_*.jsonl 2>/dev/null | paste -sd, -) || prev=""
"$py" scripts/mtf_v2/flow_head_char.py --mode knock --ks 4,5,6,7,8,9,10 --select "$o/loo_select_AA_q2l_20261129.json" \
  --task 'Action Antonym' --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --done_from "$prev" \
  --out "$d/sweep_$stamp.jsonl" > "$d/sweep_$stamp.log" 2>&1
[ -z "$prev" ] && "$py" scripts/mtf_v2/analyze_head_count.py --old "$o/hc_knock_AA_q2l_20261130.jsonl" --new "$d/sweep_$stamp.jsonl" --out "$d/summary.json" > "$d/analyze.log" 2>&1
echo ALL_DONE
