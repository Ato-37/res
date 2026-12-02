#!/usr/bin/env bash
# Snapshot of state for agent handoff (Codex <-> Claude). Read-only. Usage: bash scripts/mtf_v2/handoff_check.sh
cd "$(git rev-parse --show-toplevel)" || exit 1
echo "== git"; git branch --show-current; git log --oneline -3
echo "-- uncommitted:"; git status --short | head -10
echo "-- unpushed:"; git log --oneline @{u}.. 2>/dev/null | head -5 || echo "(no upstream)"
echo "== running jobs"; ps aux | grep -E "flow_|queue_|run_.*\.py|analyze_" | grep -v grep | awk '{print $2, $11, $12, $13, $14}' | head
echo "== GPU"; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1 | head -2
echo "== latest logs"; ls -t ~/external/mtf_v2/logs 2>/dev/null | head -3
echo "== handoff freshness"
h=$(git log -1 --format=%ct -- docs/AGENT_HANDOFF.md); e=$(git log -1 --format=%ct -- experiments/)
echo "handoff last commit: $(git log -1 --format=%cd --date=iso -- docs/AGENT_HANDOFF.md)"
echo "experiments last commit: $(git log -1 --format=%cd --date=iso -- experiments/)"
[ "${h:-0}" -lt "${e:-0}" ] && echo "WARNING: docs/AGENT_HANDOFF.md is older than the latest experiments/ commit -> update it"
