#!/usr/bin/env bash
# Run ON THE LAPTOP. Copies code + tokenizer to the node, then runs setup -> tests -> autopilot in one tmux
# session on the node, so a dropped SSH connection does not stop anything.
#   scripts/bootstrap_remote.sh <ssh-host> [autopilot args, e.g. --parallel 4]
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="$1"; shift
ARGS="${*:---parallel 4}"
ssh "$HOST" 'mkdir -p ~/tinylm-sae/checkpoints/tokenizer && (command -v tmux >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux >/dev/null))'
# anchored excludes: only the top-level data/ and checkpoints/, never src/data/
rsync -az --exclude '/.venv' --exclude '/data/' --exclude '/checkpoints/' --exclude '/runs/' \
      --exclude '._*' --exclude '.DS_Store' --exclude '__pycache__' ./ "$HOST":~/tinylm-sae/
rsync -az checkpoints/tokenizer/bpe.json "$HOST":~/tinylm-sae/checkpoints/tokenizer/
ssh "$HOST" "cd ~/tinylm-sae && mkdir -p runs && \
  tmux new-session -d -s main 'bash scripts/setup_node.sh > runs/setup.log 2>&1 \
   && source .venv/bin/activate && python -m pytest -q > runs/tests.log 2>&1 \
   && python -u scripts/autopilot.py $ARGS 2>&1 | tee -a runs/autopilot_console.log; \
   echo PIPELINE_EXIT \$? >> runs/setup.log; sleep infinity'"
echo "started on $HOST: tmux session 'main' (setup -> tests -> autopilot)"
