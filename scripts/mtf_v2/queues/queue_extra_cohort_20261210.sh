#!/usr/bin/env bash
# Extra-cohort evaluation of the fixed Action-Antonym top-10 heads on dev videos 31+ of AS/MD/OC (never used for head selection), same runner and conditions as the test runs
# (flow_format_compare_tasks.py: q2l and v2q; normal/full/restore_top10/restore_lm0..9). Protocol: experiments/2026-12-10_extra_cohort_protocol.md (reported separately from test).
# Then resumes the pooled-head LOO (OC from --done_from, then AS) that the 2026-12-10 03:02 restart stopped.
set -uo pipefail
cd "$HOME/res_mtf_local"
PY="$HOME/external/mtf-venv/bin/python"; S=scripts/mtf_v2/flow_format_compare_tasks.py; O="$HOME/external/mtf_v2/outputs/extra_cohort_20261210"; mkdir -p "$O"
L="$HOME/external/mtf_v2/outputs/pooled_heads_20261209"; SP=scripts/mtf_v2/tvbench_split_v1.json
run() { echo "== $(date '+%F %T') $*"; "$@" || echo "FAILED: $*"; }
run $PY $S --part dev --task "Object Count" --n 2 --out "$O/smoke_dev_OC.jsonl"
run $PY $S --part dev --task "Action Sequence" --out "$O/dev31_AS.jsonl"
run $PY $S --part dev --task "Moving Direction" --out "$O/dev31_MD.jsonl"
run $PY $S --part dev --task "Object Count" --out "$O/dev31_OC.jsonl"
echo "== $(date '+%F %T') EXTRA COHORT DONE"
run $PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "q2l:Object Count" --tasks "Object Count" --n_per_task 30 --split $SP --fp32_readout --done_from $L/loo_OC_q2l_20261209.jsonl --out $L/loo_OC_q2l_resume_20261210.jsonl
run $PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "q2l:Action Sequence" --tasks "Action Sequence" --n_per_task 30 --split $SP --fp32_readout --out $L/loo_AS_q2l_20261209.jsonl
echo "== $(date '+%F %T') QUEUE DONE"
