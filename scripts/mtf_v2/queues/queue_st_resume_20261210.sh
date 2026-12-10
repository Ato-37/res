#!/usr/bin/env bash
# Resume of queue_st_dev31_20261210.sh after the user moved the logit-lens job ahead: the ST dev99 v2q run was stopped at a record boundary and is
# continued (--done_from the partial file) into dev_ST_all99_v2q_part2.jsonl, then Object Count dev 1-30 as in the original queue. Runs after mtf-ll-dec10.
set -uo pipefail
cd "$HOME/res_mtf_local"
while systemctl --user is-active --quiet mtf-ll-dec10 || systemctl --user is-active --quiet mtf-extra-dec10; do sleep 30; done
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs"; R="$O/heldout_20261203/run.py"; X="$O/extra_cohort_20261210"; SP=scripts/mtf_v2/tvbench_split_v1.json
run() { echo "== $(date '+%F %T') $*"; "$@" || echo "FAILED: $*"; }
run $PY $R --mode knock --part dev --task "Scene Transition" --skip_n 0 --n_per_task 0 --n_random 10 --select "$O/loo_select_AA_v2q_20261129.json" --split $SP --fp32_readout --done_from "$X/dev_ST_all99_v2q.jsonl" --out "$X/dev_ST_all99_v2q_part2.jsonl"
echo "== $(date '+%F %T') ST DEV DONE"
run $PY scripts/mtf_v2/flow_format_compare_tasks.py --part dev --task "Object Count" --n 30 --skip_n 0 --out "$X/dev1_30_OC.jsonl"
echo "== $(date '+%F %T') QUEUE DONE"
