#!/bin/bash
# Pooled-head selection LOO for Moving Direction, Object Count, Action Sequence (q2l, dev, first 30 in hash order). Protocol: experiments/2026-12-09_pooled_heads_protocol.md
cd ~/res_mtf_local || exit 1
PY=~/external/mtf-venv/bin/python; S=scripts/mtf_v2/tvbench_split_v1.json; O=~/external/mtf_v2/outputs/pooled_heads_20261209; L=~/external/mtf_v2/logs
mkdir -p $O
$PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "q2l:Moving Direction" --tasks "Moving Direction" --n_per_task 1 --max_heads 4 --split $S --fp32_readout --out $O/smoke_MD.jsonl > $L/pooled_smoke_20261209.log 2>&1 || { echo SMOKE FAILED; exit 1; }
for T in "Moving Direction:MD" "Object Count:OC" "Action Sequence:AS"; do
  N=${T%%:*}; K=${T##*:}
  $PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "q2l:$N" --tasks "$N" --n_per_task 30 --split $S --fp32_readout --out $O/loo_${K}_q2l_20261209.jsonl > $L/pooled_loo_${K}_20261209.log 2>&1 || echo "FAILED $K"
  echo "$(date +%T) done $K"
done
echo "QUEUE DONE $(date +%T)"
