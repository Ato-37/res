#!/usr/bin/env bash
# Direct-readout Logit Lens of the 320 q2l heads (frozen AA10 vs the rest), AA test + ST test, exploratory (experiments/2026-12-10_logit_lens_top10_heads_plan.md).
# Runs after the ST/OC queue (mtf-st-dec10b) and BEFORE the AA stage-2 queue (which also waits for this unit). Smoke first; a failure ends this unit without blocking the later queues.
set -uo pipefail
cd "$HOME/res_mtf_local"
busy() { systemctl --user is-active --quiet mtf-extra-dec10 || systemctl --user is-active --quiet mtf-st-dec10b; }
while true; do while busy; do sleep 30; done; sleep 90; busy || break; done
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/logit_lens_20261210"; mkdir -p "$O"
S=scripts/mtf_v2/tvbench_split_v1.json; SEL="$HOME/external/mtf_v2/outputs/loo_select_AA_q2l_20261129.json"
F=scripts/mtf_v2/flow_logit_lens_heads.py
echo "== $(date '+%F %T') smoke"
$PY $F --out "$O/smoke_AA.jsonl" --split $S --part test --task "Action Antonym" --n_per_task 2 --select "$SEL" || { echo "LOGIT LENS SMOKE FAILED"; exit 1; }
$PY - <<PYEOF || { echo "LOGIT LENS SMOKE CHECK FAILED"; exit 1; }
import json
rows=[json.loads(l) for l in open("$O/smoke_AA.jsonl")][1:]
assert len(rows)==2 and all(len(r["temporal"])==320 and len(r["top20"])==10 for r in rows)
print("smoke ok", rows[0]["margin"])
PYEOF
for t in "Action Antonym" "Scene Transition"; do
  echo "== $(date '+%F %T') $t"
  $PY $F --out "$O/test_${t// /_}.jsonl" --split $S --part test --task "$t" --select "$SEL" || echo "FAILED $t"
done
echo "== $(date '+%F %T') LOGIT LENS DONE"
