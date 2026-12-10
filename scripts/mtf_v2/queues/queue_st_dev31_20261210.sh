#!/usr/bin/env bash
# Extra cohort for Scene Transition: dev videos 31+ (69), frozen Action-Antonym top-10 (loo_select_AA_*_20261129.json), same runner/mode as the held-out ST test
# (outputs/heldout_20261203/run.py --mode knock, 10 layer-matched random sets, fp32 readout). Waits for the running mtf-extra-dec10 queue (GPU is serial). Reported separately and pooled as in the other tasks.
set -uo pipefail
cd "$HOME/res_mtf_local"
while systemctl --user is-active --quiet mtf-extra-dec10; do sleep 60; done
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs"; R="$O/heldout_20261203/run.py"; X="$O/extra_cohort_20261210"; SP=scripts/mtf_v2/tvbench_split_v1.json
run() { echo "== $(date '+%F %T') $*"; "$@" || echo "FAILED: $*"; }
for path in q2l v2q; do
  run $PY $R --mode knock --part dev --task "Scene Transition" --skip_n 30 --n_per_task 2 --n_random 10 --select "$O/loo_select_AA_${path}_20261129.json" --split $SP --fp32_readout --out "$X/smoke_dev_ST_${path}.jsonl"
done
for path in q2l v2q; do
  run $PY $R --mode knock --part dev --task "Scene Transition" --skip_n 30 --n_per_task 0 --n_random 10 --select "$O/loo_select_AA_${path}_20261129.json" --split $SP --fp32_readout --out "$X/dev31_ST_${path}.jsonl"
done
echo "== $(date '+%F %T') ST DEV31 DONE"
