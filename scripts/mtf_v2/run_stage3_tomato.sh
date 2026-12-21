#!/usr/bin/env bash
# Stage 3 TOMATO run (preregistered: experiments/2026-12-21_stage3_tomato_prereg.md). All 1484 questions once; X=G30; null control X_dir on the 507 flagged questions. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/stage3_tomato_20261221; PY=~/external/mtf-venv/bin/python; S=$PWD/results/stage6_sets_grad_20261221.json
[ "$(sha256sum $S | cut -c1-64)" = "4756f86ba6a5006f24a2abcee47624fd679192f8262493872b20f281828f3c59" ] || { echo "sets file SHA mismatch"; exit 1; }
r=(); [ -f $O/tomato.jsonl ] && r=(--resume)
echo "== tomato $(date)"
$PY -u scripts/mtf_v2/flow_heads_tomato.py --cohort $O/cohort.json --sets $S --only G30 --ctrl_meta $O/cohort_meta.json --ctrl_set G30 --beta 1.0 --out $O/tomato.jsonl "${r[@]}"
echo "== finished $(date)"
