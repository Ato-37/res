#!/bin/bash
# Minimal head set search, q2l then v2q. Safe to rerun after a crash: every evaluation is cached in the output files.
cd ~/res_mtf_local
O=~/external/mtf_v2/outputs
for P in q2l v2q; do
  L=~/external/mtf_v2/logs/minimal_${P}_20261201.log
  ~/external/mtf-venv/bin/python scripts/mtf_v2/flow_minimal.py --path $P --select $O/loo_select_AA_${P}_20261129.json --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --n_search 30 --n_screen 15 --n_val 78 --out $O/minimal_${P}_20261201.jsonl >> $L 2>&1 || { echo FAIL $P; tail -n 5 $L; exit 1; }
  grep -E "^\[[0-9]+s\] (base|M1|F \{|M2|V_)" $L | tail -n 9 | cut -c1-600
done
