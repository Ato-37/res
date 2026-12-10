#!/usr/bin/env bash
# Second logit-lens pass (adds action-word bags and best ranks for all 320 heads). Runs after mtf-st-dec10c, before AA stage 2.
set -uo pipefail
cd "$HOME/res_mtf_local"
busy() { systemctl --user is-active --quiet mtf-extra-dec10 || systemctl --user is-active --quiet mtf-st-dec10c; }
while true; do while busy; do sleep 30; done; sleep 90; busy || break; done
PY="$HOME/external/mtf-venv/bin/python"; O="$HOME/external/mtf_v2/outputs/logit_lens2_20261210"; mkdir -p "$O"
S=scripts/mtf_v2/tvbench_split_v1.json; SEL="$HOME/external/mtf_v2/outputs/loo_select_AA_q2l_20261129.json"
F=scripts/mtf_v2/flow_logit_lens_heads.py
echo "== $(date '+%F %T') smoke"
$PY $F --out "$O/smoke_AA.jsonl" --split $S --part test --task "Action Antonym" --n_per_task 2 --select "$SEL" || { echo "LOGIT LENS SMOKE FAILED"; exit 1; }
$PY - <<PYEOF || { echo "LOGIT LENS SMOKE CHECK FAILED"; exit 1; }
import json
rows=[json.loads(l) for l in open("$O/smoke_AA.jsonl")][1:]
assert len(rows)==2 and all(len(r["temporal"])==320 and len(r["top20"])==10 and len(r["best_rank"]["action_paper"])==320 for r in rows)
print("smoke ok", rows[0]["margin"])
PYEOF
for t in "Action Antonym" "Scene Transition"; do
  echo "== $(date '+%F %T') $t"
  $PY $F --out "$O/test_${t// /_}.jsonl" --split $S --part test --task "$t" --select "$SEL" || echo "FAILED $t"
done
echo "== $(date '+%F %T') LOGIT LENS DONE"
