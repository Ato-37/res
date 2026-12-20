#!/usr/bin/env bash
# Gradient head search queue: waits for stage 5, then smoke -> validate (gate) -> search -> eval. Stops on any failed gate. Protocol: experiments/2026-12-21_grad_search_protocol.md
set -euo pipefail
cd "$(dirname "$0")/../.."
H=~/external/mtf_v2; O=$H/outputs/stage6_gradsearch_20261221; PY=~/external/mtf-venv/bin/python; S2=$H/outputs/stage2_heads_20261217/sets.json
mkdir -p $O
until grep -q "== finished" $H/outputs/stage5_samelayer_20261220/queue.log; do sleep 60; done
echo "== start $(date)"
step() { echo "== $1 $(date)"; }
[ -f $O/smoke.jsonl ] || { step smoke; $PY -u scripts/mtf_v2/flow_gradsearch.py --mode smoke --out $O/smoke.jsonl; }
$PY - <<P
import json
R=[json.loads(x) for x in open("$O/smoke.jsonl").read().splitlines()[1:]]; O=[o for r in R for o in r["orders"]]
d=max(o["logit_maxdiff"] for o in O); m=max(abs(o["m_full"]-o["m_cache"]) for o in O); print("smoke parity: max logit diff",d,"max margin diff",m)
assert d<0.5 and m<0.2, "cache path does not match full forward"
P
[ -f $O/validate.jsonl ] || { step validate; $PY -u scripts/mtf_v2/flow_gradsearch.py --mode validate --n 7 --out $O/validate.jsonl; }
[ -f $O/validate_summary.json ] || $PY scripts/mtf_v2/analyze_gradsearch.py --mode validate --run $O/validate.jsonl --out $O/validate_summary.json || { echo "== GATE FAILED (validate)"; exit 3; }
[ -f $O/search.jsonl ] || { step search; $PY -u scripts/mtf_v2/flow_gradsearch.py --mode search --out $O/search.jsonl; }
[ -f $O/sets_grad.json ] || $PY scripts/mtf_v2/analyze_gradsearch.py --mode search --run $O/search.jsonl --sets_c $S2 --split scripts/mtf_v2/tvbench_split_v1.json --out $O/sets_grad.json
sha256sum $O/sets_grad.json $O/eval_cohort.json
step eval; r=(); [ -f $O/eval.jsonl ] && r=(--resume)
$PY -u scripts/mtf_v2/flow_heads_gradeval.py --mode eval --cohort $O/eval_cohort.json --sets $O/sets_grad.json --beta 1.0 --out $O/eval.jsonl "${r[@]}"
echo "== finished $(date)"
