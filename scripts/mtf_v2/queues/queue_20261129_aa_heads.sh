#!/bin/bash
# AA q2l then v2q: leave-one-out on 30 videos, select top10, confirm on dev[30:] vs random sets. Stops at the first failure.
set -e
cd ~/res_mtf_local
PY=~/external/mtf-venv/bin/python; O=~/external/mtf_v2/outputs; L=~/external/mtf_v2/logs; S=scripts/mtf_v2/tvbench_split_v1.json
for P in q2l v2q; do
  $PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "$P:Action Antonym" --tasks "Action Antonym" --n_per_task 30 --split $S --fp32_readout --out $O/loo_AA_${P}_20261129.jsonl > $L/loo_AA_${P}_20261129.log 2>&1
  $PY scripts/mtf_v2/select_loo_conf.py $O/loo_select_AA_${P}_20261129.json $O/loo_AA_${P}_20261129.jsonl > /dev/null
  $PY scripts/mtf_v2/flow_loo_confirm.py --select $O/loo_select_AA_${P}_20261129.json --skip_n 30 --n_per_task 156 --split $S --fp32_readout --out $O/loo_confirm_AA_${P}_20261129.jsonl > $L/loo_confirm_AA_${P}_20261129.log 2>&1
  $PY scripts/mtf_v2/analyze_loo_confirm_conf.py $O/loo_confirm_AA_${P}_20261129.jsonl
done
