#!/usr/bin/env bash
# Plan: experiments/2026-12-26_multiview_contrast_plan.md. TVBench 613 then TOMATO 570 (collection only). Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=~/external/mtf-venv/bin/python; S=$PWD/results/stage6_sets_grad_20261221.json; C=~/external/mtf_v2/outputs/stage6_gradsearch_20261221/eval_cohort.json
OT=~/external/mtf_v2/outputs/multiview_tvb_20261226; OM=~/external/mtf_v2/outputs/multiview_tomato_20261226; PT=~/external/mtf_v2/outputs/tomato_pairwise_20261223
mkdir -p $OT $OM; [ -f $OM/cohort.json ] || cp $PT/cohort.json $OM/cohort.json
[ "$(sha256sum $OM/cohort.json | cut -c1-8)" = "d846dda4" ] || { echo "cohort mismatch"; exit 1; }
echo "== smoke tvb $(date)"; [ -f $OT/smoke.jsonl ] || $PY -u scripts/mtf_v2/flow_multiview_tvb.py --mode eval --cohort $C --n 2 --out $OT/smoke.jsonl
python3 - <<'P'
import json,os
p=os.path.expanduser('~/external/mtf_v2/outputs/multiview_tvb_20261226/smoke.jsonl'); r=[json.loads(l) for l in open(p)][1]; print('smoke keys', list(r['orders'][0]))
P
r=(); [ -f $OT/run.jsonl ] && r=(--resume)
echo "== tvb full $(date)"; $PY -u scripts/mtf_v2/flow_multiview_tvb.py --mode eval --cohort $C --out $OT/run.jsonl "${r[@]}"
echo "== smoke tomato $(date)"; [ -f $OM/smoke.jsonl ] || $PY -u scripts/mtf_v2/flow_multiview_tomato.py --cohort $OM/cohort.json --sets $S --only G30 --n 2 --out $OM/smoke.jsonl
r=(); [ -f $OM/run.jsonl ] && r=(--resume)
echo "== tomato full $(date)"; $PY -u scripts/mtf_v2/flow_multiview_tomato.py --cohort $OM/cohort.json --sets $S --only G30 --out $OM/run.jsonl "${r[@]}"
echo "== finished $(date)"
