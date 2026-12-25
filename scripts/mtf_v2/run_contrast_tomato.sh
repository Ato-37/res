#!/usr/bin/env bash
# Plan: experiments/2026-12-25_contrast_ceiling_tomato_plan.md. Smoke (2 q) then full 570 pairwise q. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
P=~/external/mtf_v2/outputs/tomato_pairwise_20261223; O=~/external/mtf_v2/outputs/contrast_tomato_20261225; PY=~/external/mtf-venv/bin/python; S=$PWD/results/stage6_sets_grad_20261221.json
mkdir -p $O; [ -f $O/cohort.json ] || cp $P/cohort.json $O/cohort.json
[ "$(sha256sum $O/cohort.json | cut -c1-8)" = "d846dda4" ] || { echo "cohort mismatch"; exit 1; }
echo "== smoke $(date)"
[ -f $O/smoke.jsonl ] || $PY -u scripts/mtf_v2/flow_contrast_tomato.py --cohort $O/cohort.json --sets $S --only G30 --n 2 --out $O/smoke.jsonl
r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== full $(date)"
$PY -u scripts/mtf_v2/flow_contrast_tomato.py --cohort $O/cohort.json --sets $S --only G30 --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
