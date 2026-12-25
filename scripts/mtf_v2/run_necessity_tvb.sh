#!/usr/bin/env bash
# Plan: experiments/2026-12-25_head_necessity_plan.md. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/necessity_tvb_20261225; PY=~/external/mtf-venv/bin/python; S=$PWD/results/stage6_sets_grad_20261221.json; C=~/external/mtf_v2/outputs/stage6_gradsearch_20261221/eval_cohort.json
[ "$(sha256sum $S | cut -c1-64)" = "4756f86ba6a5006f24a2abcee47624fd679192f8262493872b20f281828f3c59" ] || { echo "sets SHA mismatch"; exit 1; }
mkdir -p $O; r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== necessity $(date)"
$PY -u scripts/mtf_v2/flow_necessity_tvb.py --cohort $C --sets $S --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
