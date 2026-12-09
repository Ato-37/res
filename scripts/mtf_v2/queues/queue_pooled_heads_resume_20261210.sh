#!/bin/bash
# Resume of queue_pooled_heads_20261209.sh (stopped by user at MD ~28/30). MD continues via --done_from, then OC, AS. Protocol unchanged.
cd ~/res_mtf_local || exit 1
PY=~/external/mtf-venv/bin/python; S=scripts/mtf_v2/tvbench_split_v1.json; O=~/external/mtf_v2/outputs/pooled_heads_20261209; L=~/external/mtf_v2/logs
$PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "q2l:Moving Direction" --tasks "Moving Direction" --n_per_task 30 --split $S --fp32_readout --done_from $O/loo_MD_q2l_20261209.jsonl --out $O/loo_MD_q2l_resume_20261210.jsonl > $L/pooled_loo_MD_resume_20261210.log 2>&1 || echo "FAILED MD"
echo "$(date +%T) done MD"
for T in "Object Count:OC" "Action Sequence:AS"; do
  N=${T%%:*}; K=${T##*:}
  $PY scripts/mtf_v2/flow_loo.py --mode loo --pairs "q2l:$N" --tasks "$N" --n_per_task 30 --split $S --fp32_readout --out $O/loo_${K}_q2l_20261209.jsonl > $L/pooled_loo_${K}_20261209.log 2>&1 || echo "FAILED $K"
  echo "$(date +%T) done $K"
done
echo "QUEUE DONE $(date +%T)"
