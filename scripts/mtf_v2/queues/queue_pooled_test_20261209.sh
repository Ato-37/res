#!/bin/bash
# Stage B: wait for the LOO queue, freeze P10 (select_pooled.py), smoke, then evaluate restore_P10 on the test sets. Protocol: experiments/2026-12-09_pooled_heads_protocol.md
cd ~/res_mtf_local || exit 1
PY=~/external/mtf-venv/bin/python; O=~/external/mtf_v2/outputs/pooled_heads_20261209; L=~/external/mtf_v2/logs
while systemctl --user is-active --quiet mtf-pooled-dec09b; do sleep 60; done
for K in MD OC AS; do [ -s $O/loo_${K}_q2l_20261209.jsonl ] || { echo "missing LOO $K"; exit 1; }; done
$PY scripts/mtf_v2/select_pooled.py $O/pooled_select_20261209.json AA=$HOME/external/mtf_v2/outputs/loo_AA_q2l_20261129.jsonl MD=$O/loo_MD_q2l_20261209.jsonl OC=$O/loo_OC_q2l_20261209.jsonl AS=$O/loo_AS_q2l_20261209.jsonl > $L/pooled_select_20261209.log 2>&1 || { echo "SELECT FAILED"; exit 1; }
echo "$(date +%T) P10 frozen: $(sha256sum $O/pooled_select_20261209.json | cut -c1-16)"
$PY scripts/mtf_v2/flow_restore_p10.py --p10 $O/pooled_select_20261209.json --part test --task "Moving Direction" --n 2 --out $O/smoke_test_MD.jsonl > $L/pooled_smoke_test_20261209.log 2>&1 || { echo "TEST SMOKE FAILED"; exit 1; }
for T in "Moving Direction:MD" "Action Antonym:AA" "Action Sequence:AS" "Object Count:OC" "Scene Transition:ST"; do
  N=${T%%:*}; K=${T##*:}
  $PY scripts/mtf_v2/flow_restore_p10.py --p10 $O/pooled_select_20261209.json --part test --task "$N" --out $O/test_${K}_P10_20261209.jsonl > $L/pooled_test_${K}_20261209.log 2>&1 || echo "FAILED $K"
  echo "$(date +%T) done test $K"
done
echo "STAGE B DONE $(date +%T)"
