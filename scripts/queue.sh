#!/usr/bin/env bash
# Start a run queue in a detached tmux session.
#   scripts/queue.sh <session-name> <parallel> <config>...
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; PAR="$2"; shift 2
mkdir -p runs
tmux new-session -d -s "$NAME" "source .venv/bin/activate && python -u scripts/run_queue.py --parallel $PAR $* 2>&1 | tee -a runs/queue_$NAME.log"
echo "queue '$NAME' started (tmux attach -t $NAME; log runs/queue_$NAME.log)"
