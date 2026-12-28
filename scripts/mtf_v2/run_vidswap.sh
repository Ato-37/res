#!/usr/bin/env bash
# Plan: experiments/2026-12-29_video_swap_plan.md (stage 1). Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/vidswap_20261229; PY=~/external/mtf-venv/bin/python
mkdir -p $O; r=(); [ -f $O/run.jsonl ] && r=(--resume)
echo "== vidswap $(date)"
$PY -u scripts/mtf_v2/flow_vidswap.py --out $O/run.jsonl "${r[@]}"
echo "== finished $(date)"
