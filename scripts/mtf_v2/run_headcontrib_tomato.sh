#!/usr/bin/env bash
# Plan: experiments/2026-12-22_g30_head_contribution_plan.md (revision 2026-12-24). Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/headcontrib_tomato_20261224; PY=~/external/mtf-venv/bin/python; S=$PWD/results/stage6_sets_grad_20261221.json
[ "$(sha256sum $S | cut -c1-64)" = "4756f86ba6a5006f24a2abcee47624fd679192f8262493872b20f281828f3c59" ] || { echo "sets SHA mismatch"; exit 1; }
[ "$(sha256sum $O/cohort.json | cut -c1-8)" = "d846dda4" ] || { echo "cohort mismatch"; exit 1; }
r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== headcontrib $(date)"
$PY -u scripts/mtf_v2/flow_heads_headcontrib.py --cohort $O/cohort.json --sets $S --only G30 --beta 1.0 --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
