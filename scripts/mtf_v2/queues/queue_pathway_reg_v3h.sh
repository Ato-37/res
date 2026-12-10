#!/usr/bin/env bash
# v3h queue (protocol: experiments/2026-12-10_pathway_reg_v3h_protocol.md). Run on perseverance inside tmux, one GPU job at a time.
# usage: queue_pathway_reg_v3h.sh PHASE   PHASE = gate | train | eval
set -euo pipefail
cd "$(dirname "$0")/../../.."
R="bash scripts/mtf_v2/queues/run_pathway_reg.sh"; C="--config scripts/mtf_v2/configs/pathway_reg_v3h.json"
export PATHREG_SCRIPT=scripts/mtf_v2/train_pathway_reg_v3.py
run() { name="$1"; shift; $R "$name" -- "$@"; }
O="$HOME/mtf/outputs/pathway_reg"
case "$1" in
  gate)  run v3h_gate_20261210 --mode layer_check $C ;;
  train) for s in 0 1; do for c in C3 C4; do run v3h_train_${c}_s${s}_20261210 --mode train --cond $c --seed $s $C; done; done ;;
  eval)  for a in "$O"/v3_train_C0_s{0,1}_20261209/adapter "$O"/v3h_train_{C3,C4}_s{0,1}_20261210/adapter; do [ -f "$a/adapter_model.safetensors" ] || { echo "missing adapter $a"; exit 1; }; done
         run v3h_test_base_20261210 --mode eval --part test --allow_test $C
         for s in 0 1; do
           run v3h_test_C0_s${s}_20261210 --mode eval --part test --allow_test $C --adapter "$O/v3_train_C0_s${s}_20261209/adapter"
           for c in C3 C4; do run v3h_test_${c}_s${s}_20261210 --mode eval --part test --allow_test $C --adapter "$O/v3h_train_${c}_s${s}_20261210/adapter"; done
         done ;;
  *) echo "unknown phase"; exit 1 ;;
esac
echo "PHASE $1 DONE"
