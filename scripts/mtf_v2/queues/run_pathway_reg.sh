#!/usr/bin/env bash
# Pathway-regularization fine-tuning runner for the lab server (perseverance). Plan: experiments/2026-12-08_pathway_regularization_training_plan.md
# PATHREG_SCRIPT overrides the python script (default: the v2 script).
# Usage: bash scripts/mtf_v2/queues/run_pathway_reg.sh NAME -- <train_pathway_reg.py args except --out>
# Writes ~/mtf/outputs/pathway_reg/NAME (never overwritten), then copies log.jsonl + manifest.json (no adapters, no media)
# to ~/mtf/publish/pathway_reg/NAME (outside the checkout, so git pull never collides): the server has no GitHub credentials, so publish from the workstation.
set -euo pipefail
NAME="$1"; shift; [ "${1:-}" = "--" ] && shift
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$REPO"
source "$HOME/mtf/env.sh"
# Prefer the node-local copies (made 2026-12-09 to take read load off the shared NAS); fall back to the NAS paths.
LOCAL=/var/tmp/okamoto_mtf
[ -f "$LOCAL/models/LLaVA-NeXT-7B-Video-FT/config.json" ] && [ -f "$LOCAL/model_sha256.txt" ] && export MTF_MODEL_PATH="$LOCAL/models/LLaVA-NeXT-7B-Video-FT"
[ -d "$LOCAL/TVBench/video" ] && export MTF_TVBENCH_DIR="$LOCAL/TVBench"
echo "model: ${MTF_MODEL_PATH}  tvbench: ${MTF_TVBENCH_DIR:-nas default}"
PY="${PATHREG_PY:-$HOME/mtf/venv310/bin/python}"; OUT="$HOME/mtf/outputs/pathway_reg/$NAME"; PUB="$HOME/mtf/publish/pathway_reg/$NAME"
[ -e "$OUT" ] && { echo "exists $OUT"; exit 1; }
[ -e "$PUB" ] && { echo "exists $PUB"; exit 1; }
mkdir -p "$(dirname "$OUT")" "$HOME/mtf/logs"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader
echo "== $(date '+%F %T') start $NAME on $(hostname) commit $(git rev-parse --short HEAD)"
set +e
"$PY" "${PATHREG_SCRIPT:-scripts/mtf_v2/train_pathway_reg.py}" --out "$OUT" "$@"
RC=$?
set -e
echo "== $(date '+%F %T') exit $RC"
[ -d "$OUT" ] || exit "$RC"
mkdir -p "$PUB"
for f in log.jsonl manifest.json; do [ -f "$OUT/$f" ] && cp "$OUT/$f" "$PUB/"; done
echo "{\"exit_code\": $RC, \"finished\": \"$(date '+%FT%T%z')\"}" > "$PUB/status.json"
if grep -q "$HOME" "$PUB"/*; then echo "WARNING: absolute path found in $PUB; do not publish as is"; fi
du -sh "$PUB"
echo "== wrote $PUB"
exit "$RC"
