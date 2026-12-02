#!/bin/bash
cd ~/res_mtf_local
PY=~/external/mtf-venv/bin/python; O=$HOME/external/mtf_v2/outputs; L=$HOME/external/mtf_v2/logs
S="--split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --tasks Action_x"
C=(--split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --tasks "Action Antonym,Scene Transition" --n_per_task 30)
$PY scripts/mtf_v2/flow_loo.py --out $O/loo_gate_20261127.jsonl "${C[@]}" --mode gate > $L/loo_gate_20261127.log 2>&1 || exit 1
$PY scripts/mtf_v2/gate_loo.py $O/loo_gate_20261127.jsonl > $O/loo_gate_pairs_20261127.txt 2> $L/loo_gate_verdict_20261127.log || exit 1
P=$(cat $O/loo_gate_pairs_20261127.txt); [ -z "$P" ] && exit 0
$PY scripts/mtf_v2/flow_loo.py --out $O/loo_main_20261127.jsonl "${C[@]}" --mode loo --pairs "$P" > $L/loo_main_20261127.log 2>&1
