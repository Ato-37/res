#!/usr/bin/env bash
# Option-dispersion diagnostic (plan: experiments/2026-12-23_option_dispersion_plan.md). Smoke (2 questions) then full (570 pairwise questions). Waits for the GPU to be free.
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/dispersion_tomato_20261223; PY=~/external/mtf-venv/bin/python; S=$PWD/results/stage6_sets_grad_20261221.json
[ "$(sha256sum $S | cut -c1-64)" = "4756f86ba6a5006f24a2abcee47624fd679192f8262493872b20f281828f3c59" ] || { echo "sets SHA mismatch"; exit 1; }
while systemctl --user is-active --quiet mtf-tomatopw; do sleep 60; done
echo "== dispersion smoke $(date)"
[ -f $O/smoke.jsonl ] || $PY -u scripts/mtf_v2/flow_dispersion_tomato.py --cohort $O/cohort570.json --sets $S --beta 1.0 --n 2 --out $O/smoke.jsonl
echo "== dispersion full $(date)"
$PY -u scripts/mtf_v2/flow_dispersion_tomato.py --cohort $O/cohort570.json --sets $S --beta 1.0 --out $O/run.jsonl
echo "== finished $(date)"
