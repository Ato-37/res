#!/usr/bin/env bash
# Pairwise (gold vs 1 random distractor) follow-up on TVBench 4-option tasks (MD, OC; 379 videos). Plan: experiments/2026-12-22_pairwise_tvbench_plan.md. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/pairwise_tvbench_20261222; PY=~/external/mtf-venv/bin/python
r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== pairwise $(date)"
$PY -u scripts/mtf_v2/flow_heads_pairwise.py --mode eval --cohort $O/cohort.json --sets $O/sets3.json --beta 1.0 --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
