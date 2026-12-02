#!/bin/bash
# Restore-top-k curve, v2q then q2l. Safe to rerun after a crash (cached in the output files).
cd ~/res_mtf_local
O=~/external/mtf_v2/outputs
for P in v2q q2l; do
  L=~/external/mtf_v2/logs/curve_${P}_20261202.log; N=$O/curve_${P}_20261202.jsonl
  [ -f $N ] || cp $O/minimal_${P}_20261201.jsonl $N
  ~/external/mtf-venv/bin/python scripts/mtf_v2/flow_curve.py --path $P --select $O/loo_select_AA_${P}_20261129.json --loo $O/loo_AA_${P}_20261129.jsonl --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --n_search 30 --n_screen 15 --n_val 78 --out $N >> $L 2>&1 || { echo FAIL $P; tail -n 5 $L; exit 1; }
  echo "== $P"; grep -E "^\[[0-9]+s\] curve" $L | cut -c1-300
done
