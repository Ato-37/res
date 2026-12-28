#!/usr/bin/env bash
# Plan: experiments/2026-12-28_head_knockout_accuracy_plan.md. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/headblock_acc_20261228; PY=~/external/mtf-venv/bin/python; C=~/external/mtf_v2/outputs/stage6_gradsearch_20261221/eval_cohort.json; S=$PWD/results/mtf_attention_control_sets_20261205.json
mkdir -p $O; r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== headblock $(date)"
$PY -u scripts/mtf_v2/flow_headblock_acc.py --cohort $C --sets $S --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
