#!/usr/bin/env bash
# Pathway-mix experiment (protocol: experiments/2026-12-08_pathway_mix_protocol.md). Waits for the format-comparison job, then smoke -> parity -> full -> analysis.
set -euo pipefail
cd "$HOME/res_mtf_local"
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/pathway_mix_20261208"; mkdir -p "$O"
STORED="$HOME/external/outputs/pooled_5task_pruning_20261110/effective-pathway-7b/m/jsons/00_Action Antonym.json"
while systemctl --user is-active --quiet mtf-fmt-dec08; do sleep 120; done
run() { echo "== $(date '+%F %T') $*"; "$@"; }
run $PY scripts/mtf_v2/flow_pathway_mix.py --n 8 --out "$O/smoke.jsonl"
run $PY scripts/mtf_v2/analyze_pathway_mix.py --files "$O/smoke.jsonl" --parity "$STORED" --parity-only
run $PY scripts/mtf_v2/flow_pathway_mix.py --out "$O/aa_full.jsonl"
run $PY scripts/mtf_v2/analyze_pathway_mix.py --files "$O/aa_full.jsonl" --parity "$STORED" --out "$O/summary.json"
echo "== $(date '+%F %T') QUEUE DONE"
