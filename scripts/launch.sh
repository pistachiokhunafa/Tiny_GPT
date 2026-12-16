#!/usr/bin/env bash
# Launch a training run inside a detached tmux session on the GPU node, logging to runs/<name>/train.log.
#   scripts/launch.sh <config.yaml> [--resume]
# Re-running with --resume continues from checkpoints/<run_id>/ckpt_latest.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
CFG="$1"; shift || true
NAME=$(python -c "import yaml,sys;print(yaml.safe_load(open('$CFG'))['run_id'])")
mkdir -p "runs/$NAME"
tmux new-session -d -s "$NAME" \
  "source .venv/bin/activate && python -u -m src.train --config '$CFG' $* 2>&1 | tee -a 'runs/$NAME/train.log'"
echo "started tmux session '$NAME' (attach: tmux attach -t $NAME; log: runs/$NAME/train.log)"
