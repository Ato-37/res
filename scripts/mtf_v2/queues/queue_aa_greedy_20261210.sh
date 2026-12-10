#!/usr/bin/env bash
# Stage 3 (greedy, interaction-aware): experiments/2026-12-10_aa_full_selection_protocol.md. Waits for the stage-2 queue (serial GPU).
set -uo pipefail
cd "$HOME/res_mtf_local"
while true; do
  while systemctl --user is-active --quiet mtf-aa-stage2b; do sleep 60; done
  sleep 120; systemctl --user is-active --quiet mtf-aa-stage2b || break
done
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/aa_reselect_20261210"
run() { echo "== $(date '+%F %T') $*"; "$@" || echo "FAILED: $*"; }
[ -s "$O/stage2_AA_q2l.jsonl" ] || { echo "stage2 output missing"; exit 1; }
SM="$O/smoke_greedy.jsonl"; rm -f "$SM"
# smoke first (1 video, 3 candidates, 2 steps); abort the real run if it fails
$PY scripts/mtf_v2/flow_greedy.py --cand_file results/aa_stage2_candidates_20261210.json --n_cand 3 --skip_n 30 --n_videos 1 --steps 2 --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --out "$SM" || { echo "GREEDY SMOKE FAILED"; exit 1; }
grep -c chosen "$SM"
run $PY scripts/mtf_v2/flow_greedy.py --stage2 "$O/stage2_AA_q2l.jsonl" --n_cand 20 --skip_n 30 --n_videos 60 --steps 10 --split scripts/mtf_v2/tvbench_split_v1.json --fp32_readout --out "$O/greedy_AA_q2l.jsonl" --resume
echo "== $(date '+%F %T') GREEDY DONE"
