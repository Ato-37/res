#!/usr/bin/env bash
# v3 queue (protocol: experiments/2026-12-09_pathway_reg_v3_protocol.md). Run on perseverance inside tmux.
# usage: queue_pathway_reg_v3.sh PHASE   PHASE = gate | train01 | eval01 | train2 | eval2
# gate: base model, monitor, original order. train01: C0,C1,C2 x seeds 0,1. eval01: base + 6 models on test (opens test once).
cd "$(dirname "$0")/../../.."
R="bash scripts/mtf_v2/queues/run_pathway_reg.sh"; V=scripts/mtf_v2/train_pathway_reg_v3.py; C="--config scripts/mtf_v2/configs/pathway_reg_v3.json"
export PATHREG_SCRIPT=$V
run() { name="$1"; shift; $R "$name" -- "$@"; }
ad() { echo "--adapter $HOME/mtf/outputs/pathway_reg/v3_train_${1}_s${2}_20261209/adapter"; }
case "$1" in
  gate)    run v3_gate_20261209 --mode layer_check $C ;;
  train01) for s in 0 1; do for c in C0 C1 C2; do run v3_train_${c}_s${s}_20261209 --mode train --cond $c --seed $s $C; done; done ;;
  eval01)  run v3_test_base_20261209 --mode eval --part test --allow_test $C
           for s in 0 1; do for c in C0 C1 C2; do run v3_test_${c}_s${s}_20261209 --mode eval --part test --allow_test $C $(ad $c $s); done; done ;;
  train2)  for c in C0 C1 C2; do run v3_train_${c}_s2_20261209 --mode train --cond $c --seed 2 $C; done ;;
  eval2)   for c in C0 C1 C2; do run v3_test_${c}_s2_20261209 --mode eval --part test --allow_test $C $(ad $c 2); done ;;
  blank)   run v3_blank_base_20261209 --mode eval --part test --allow_test --blank_video $C
           for c in C0 C1 C2; do run v3_blank_${c}_s0_20261209 --mode eval --part test --allow_test --blank_video $C $(ad $c 0); done ;;
  *) echo "unknown phase"; exit 1 ;;
esac
echo "PHASE $1 DONE"
