#!/usr/bin/env bash
# TOMATO pairwise, G10 only (same cohort/pairs as run_tomato_pairwise.sh). Plan: experiments/2026-12-24_g10_tomato_pairwise_plan.md. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
P=~/external/mtf_v2/outputs/tomato_pairwise_20261223; O=~/external/mtf_v2/outputs/tomato_pairwise_g10_20261224; PY=~/external/mtf-venv/bin/python; S=$PWD/results/stage6_sets_grad_20261221.json
[ "$(sha256sum $S | cut -c1-64)" = "4756f86ba6a5006f24a2abcee47624fd679192f8262493872b20f281828f3c59" ] || { echo "sets SHA mismatch"; exit 1; }
mkdir -p $O; [ -f $O/cohort.json ] || cp $P/cohort.json $O/cohort.json
r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== g10 pairwise $(date)"
$PY -u scripts/mtf_v2/flow_heads_tomato_pairwise.py --cohort $O/cohort.json --sets $S --only G10 --beta 1.0 --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
