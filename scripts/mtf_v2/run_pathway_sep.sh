#!/usr/bin/env bash
# Plan: experiments/2026-12-27_pathway_separation_plan.md. Resume: --done_from is not needed; if run.jsonl exists, move it to run_partial.jsonl and relaunch with --done_from.
set -euo pipefail
cd "$(dirname "$0")/../.."
O=~/external/mtf_v2/outputs/pathway_sep_20261227; PY=~/external/mtf-venv/bin/python; mkdir -p $O
if [ -f $O/run.jsonl ]; then mv $O/run.jsonl $O/run_part_$(date +%H%M%S).jsonl; fi
d=$( (ls $O/run_part_*.jsonl 2>/dev/null || true) | paste -sd, -); extra=(); [ -n "$d" ] && extra=(--done_from "$d")
echo "== pathway_sep $(date)"
$PY -u scripts/mtf_v2/flow_pathway_sep.py --out $O/run.jsonl "${extra[@]}"
echo "== finished $(date)"
