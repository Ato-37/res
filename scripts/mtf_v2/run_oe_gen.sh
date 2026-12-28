#!/usr/bin/env bash
# Plan: experiments/2026-12-28_open_ended_accuracy_plan.md (stage 1). Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/oe_gen_20261228; PY=~/external/mtf-venv/bin/python
mkdir -p $O; r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== oegen $(date)"
$PY -u scripts/mtf_v2/flow_oe_gen.py --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
