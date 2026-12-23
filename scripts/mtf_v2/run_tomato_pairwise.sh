#!/usr/bin/env bash
# TOMATO pairwise (gold vs 1 random distractor), Direction+ShapeTrend n>=5 (570 q). Plan: experiments/2026-12-23_tomato_pairwise_plan.md. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/tomato_pairwise_20261223; PY=~/external/mtf-venv/bin/python; S=$PWD/results/stage6_sets_grad_20261221.json
[ "$(sha256sum $S | cut -c1-64)" = "4756f86ba6a5006f24a2abcee47624fd679192f8262493872b20f281828f3c59" ] || { echo "sets SHA mismatch"; exit 1; }
r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== tomato pairwise $(date)"
$PY -u scripts/mtf_v2/flow_heads_tomato_pairwise.py --cohort $O/cohort.json --sets $S --only G30 --ctrl_meta $O/cohort_meta.json --ctrl_set G30 --beta 1.0 --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
