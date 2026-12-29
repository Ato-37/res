#!/usr/bin/env bash
# Plan: experiments/2026-12-29_video_swap_plan.md (stage 2). Action Sequence first, then Action Antonym. Safe to relaunch (--resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/vidswap_20261229; PY=~/external/mtf-venv/bin/python
for T in "Action Sequence" "Action Antonym"; do
  f=$O/block_$(echo "$T" | tr 'A-Z ' 'a-z_').jsonl; r=(); [ -f "$f" ] && r=(--resume)
  echo "== block $T $(date)"
  $PY -u scripts/mtf_v2/flow_vidswap_block.py --out "$f" --task "$T" --stage1 $O/run.jsonl --sets results/mtf_attention_control_sets_20261205.json "${r[@]}"
done
echo "== finished $(date)"
