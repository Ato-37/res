#!/usr/bin/env bash
# Pathway-regularization fine-tuning runner for the lab server (perseverance). Plan: experiments/2026-12-08_pathway_regularization_training_plan.md
# Usage: bash scripts/mtf_v2/queues/run_pathway_reg.sh NAME -- <train_pathway_reg.py args except --out>
# Writes ~/mtf/outputs/pathway_reg/NAME (never overwritten), then publishes log.jsonl + manifest.json (no adapters, no media)
# to results/pathway_reg/NAME on the current branch and pushes. Adapters stay on the server.
set -euo pipefail
NAME="$1"; shift; [ "${1:-}" = "--" ] && shift
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$REPO"
source "$HOME/mtf/env.sh"
PY="$HOME/mtf/venv310/bin/python"; OUT="$HOME/mtf/outputs/pathway_reg/$NAME"; PUB="results/pathway_reg/$NAME"
[ -e "$OUT" ] && { echo "exists $OUT"; exit 1; }
[ -e "$PUB" ] && { echo "exists $PUB"; exit 1; }
mkdir -p "$(dirname "$OUT")" "$HOME/mtf/logs"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader
echo "== $(date '+%F %T') start $NAME on $(hostname) commit $(git rev-parse --short HEAD)"
set +e
"$PY" scripts/mtf_v2/train_pathway_reg.py --out "$OUT" "$@"
RC=$?
set -e
echo "== $(date '+%F %T') exit $RC"
[ -d "$OUT" ] || exit "$RC"
mkdir -p "$PUB"
for f in log.jsonl manifest.json; do [ -f "$OUT/$f" ] && cp "$OUT/$f" "$PUB/"; done
echo "{\"exit_code\": $RC, \"finished\": \"$(date '+%FT%T%z')\"}" > "$PUB/status.json"
if grep -q "$HOME" "$PUB"/* ; then echo "absolute path found in $PUB; not publishing"; exit 1; fi
du -sh "$PUB"
git add -- "$PUB"
git commit -q -m "pathway_reg: publish $NAME (exit $RC)" -- "$PUB"
for i in 1 2 3; do git pull -q --rebase origin "$(git branch --show-current)" && git push -q origin HEAD && break; sleep 10; done
echo "== published $PUB at $(git rev-parse --short HEAD)"
exit "$RC"
