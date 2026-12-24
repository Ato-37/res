#!/usr/bin/env bash
# Contrast-ceiling diagnostic (plan: experiments/2026-12-24_contrast_ceiling_plan.md). Waits for the GPU (mtf-headcontrib), then smoke (2 videos), then MD (all 232, rev+flip), then TVBench AA/AS/ST (613 cohort, rev).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/contrast_ceiling_20261224; PY=~/external/mtf-venv/bin/python; C=~/external/mtf_v2/outputs/stage6_gradsearch_20261221/eval_cohort.json
mkdir -p $O
while systemctl --user is-active --quiet mtf-headcontrib; do sleep 60; done
echo "== smoke $(date)"
[ -f $O/smoke.jsonl ] || $PY -u scripts/mtf_v2/flow_contrast_ceiling.py --mode eval --tasks "Moving Direction" --part all --n 1 --flip --out $O/smoke.jsonl
r=(); [ -f $O/md.jsonl ] && r=(--resume)
echo "== MD $(date)"
$PY -u scripts/mtf_v2/flow_contrast_ceiling.py --mode eval --tasks "Moving Direction" --part all --flip --out $O/md.jsonl "${r[@]}"
r=(); [ -f $O/tvb613.jsonl ] && r=(--resume)
echo "== TVBench 613 $(date)"
$PY -u scripts/mtf_v2/flow_contrast_ceiling.py --mode eval --cohort $C --out $O/tvb613.jsonl "${r[@]}"
echo "== finished $(date)"
