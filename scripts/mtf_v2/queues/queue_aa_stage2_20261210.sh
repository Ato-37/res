#!/usr/bin/env bash
# Stage 2 of the AA-wide head re-selection (experiments/2026-12-10_aa_full_selection_protocol.md): re-score the 40 stage-1 candidates on AA dev videos 31-186.
# Waits for the other GPU queues (serial GPU).
set -uo pipefail
cd "$HOME/res_mtf_local"
busy() { systemctl --user is-active --quiet mtf-extra-dec10 || systemctl --user is-active --quiet mtf-st-dec10b || systemctl --user is-active --quiet mtf-ll-dec10 || systemctl --user is-active --quiet mtf-st-dec10c || systemctl --user is-active --quiet mtf-ll2-dec10; }
# re-check after a delay: the ST queue starts within 60 s of the extra queue ending (avoid two GPU jobs at once)
while true; do while busy; do sleep 60; done; sleep 150; busy || break; done
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/aa_reselect_20261210"; mkdir -p "$O"
run() { echo "== $(date '+%F %T') $*"; "$@" || echo "FAILED: $*"; }
run $PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "q2l:Action Antonym" --tasks "Action Antonym" --skip_n 30 --n_per_task 156 --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --heads_file results/aa_stage2_candidates_20261210.json --out "$O/stage2_AA_q2l.jsonl"
echo "== $(date '+%F %T') STAGE2 DONE"
