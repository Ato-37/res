#!/bin/bash
# ff x Action Antonym head search: LOO (30 videos) -> select top10 -> characterise on dev[30:] (AA) and transfer (ST). Rerun after a crash:
# LOO resumes through --done_from; characterisation reruns from scratch per file if missing.
cd ~/res_mtf_local
PY=~/external/mtf-venv/bin/python; O=~/external/mtf_v2/outputs; L=~/external/mtf_v2/logs; S=scripts/mtf_v2/tvbench_split_v1.json
f=$O/loo_AA_ff_20261202.jsonl
if [ ! -f $O/loo_select_AA_ff_20261202.json ]; then
  DF=""; for x in $O/loo_AA_ff_20261202*.jsonl; do [ -f "$x" ] && DF="$DF,$x"; done
  N=$O/loo_AA_ff_20261202_$(date +%H%M%S).jsonl
  $PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "ff:Action Antonym" --tasks "Action Antonym" --n_per_task 30 --split $S --fp32_readout ${DF:+--done_from ${DF#,}} --out $N >> $L/loo_AA_ff_20261202.log 2>&1 || { echo FAIL loo; tail -n 5 $L/loo_AA_ff_20261202.log; exit 1; }
  $PY scripts/mtf_v2/select_loo_conf.py $O/loo_select_AA_ff_20261202.json $O/loo_AA_ff_20261202*.jsonl > /dev/null || { echo FAIL select; exit 1; }
fi
for T in AA ST; do
  [ $T = AA ] && N="Action Antonym" || N="Scene Transition"
  OUT=$O/hc_knock_${T}_ff_20261202.jsonl
  [ -f $OUT ] && continue
  $PY scripts/mtf_v2/flow_head_char.py --mode knock --select $O/loo_select_AA_ff_20261202.json --task "$N" --split $S --fp32_readout --out $OUT >> $L/hc_knock_${T}_ff_20261202.log 2>&1 || { rm -f $OUT; echo FAIL knock $T; tail -n 5 $L/hc_knock_${T}_ff_20261202.log; exit 1; }
  BONF=2 $PY scripts/mtf_v2/analyze_head_char.py $OUT 2>&1 | grep -v pynvml
done
