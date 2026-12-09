#!/usr/bin/env bash
# Protocol: experiments/2026-12-09_pathway_mix_protected_protocol.md. smoke -> parity -> stage1 (30/43) -> gate -> stage2 (20/43) only if gate passes.
set -euo pipefail
cd "$HOME/res_mtf_local"
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/pathway_mix_protected_20261209"; mkdir -p "$O"
STORED="$HOME/external/outputs/pooled_5task_pruning_20261110/effective-pathway-7b/m/jsons/00_Action Antonym.json"
REF="$HOME/external/mtf_v2/outputs/pathway_mix_20261208/aa_full.jsonl"
export PYTHONPATH=scripts/mtf_v2
run() { echo "== $(date '+%F %T') $*"; "$@"; }
run $PY scripts/mtf_v2/flow_pathway_mix_protected.py --n 8 --out "$O/smoke.jsonl"
run $PY scripts/mtf_v2/analyze_pathway_mix_protected.py --files "$O/smoke.jsonl" --parity "$STORED" --parity-only
run $PY scripts/mtf_v2/flow_pathway_mix_protected.py --out "$O/s1_30_13.jsonl"
run $PY scripts/mtf_v2/analyze_pathway_mix_protected.py --files "$O/s1_30_13.jsonl" --ref "$REF" --parity "$STORED" --out "$O/s1_summary.json"
if $PY -c "import json,sys; sys.exit(0 if json.load(open('$O/s1_summary.json'))['gate_noninferior'] else 1)"; then
  echo "== GATE PASSED -> stage 2 (20/43)"
  run $PY scripts/mtf_v2/flow_pathway_mix_protected.py --share $(python3 -c "print(20/43)") --out "$O/s2_20_23.jsonl"
  run $PY scripts/mtf_v2/analyze_pathway_mix_protected.py --files "$O/s2_20_23.jsonl" --parity "$STORED" --out "$O/s2_summary.json"
else echo "== GATE FAILED -> stage 2 not run"; fi
echo "== $(date '+%F %T') QUEUE DONE"
