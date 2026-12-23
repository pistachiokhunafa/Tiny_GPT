#!/usr/bin/env bash
# Run ON THE LAPTOP. Pull small result files from the GPU node into this repo, commit and push.
#   scripts/sync_results.sh [ssh-host]           one sync
#   LOOP=900 scripts/sync_results.sh e2e-gpu     sync every 15 minutes
# Never copies data/, checkpoints/, wandb/, *.pt, *.bin or any file over 1 MB (data and weights stay out of git).
set -uo pipefail
cd "$(dirname "$0")/.."
HOST="${1:-e2e-gpu}"
sync_once() {
  rsync -az --max-size=1m --exclude '*.pt' --exclude '*.tmp' --exclude '*.bin' --exclude 'ckpt*' \
        "$HOST":~/tinylm-sae/results/ results/ || return 1
  rsync -az --max-size=1m --exclude '*.pt' --exclude '*.tmp' --exclude 'ckpt*' --exclude 'wandb' \
        "$HOST":~/tinylm-sae/runs/ runs/ || return 1
  # configs generated on the node (main runs, SAE configs); never overwrite files that exist here
  rsync -az --ignore-existing "$HOST":~/tinylm-sae/configs/ configs/ || return 1
  find results runs configs -name '._*' -delete 2>/dev/null
  git add results runs configs
  if git diff --cached --quiet; then
    echo "$(date '+%H:%M:%S') no new results"
  else
    git commit -q -m "Sync results from GPU node ($(date '+%Y-%m-%d %H:%M'))

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q 2>&1 | grep -v '^remote:' ; echo "$(date '+%H:%M:%S') pushed $(git rev-parse --short HEAD)"
  fi
}
if [ -n "${LOOP:-}" ]; then
  while true; do sync_once || echo "$(date '+%H:%M:%S') sync failed (node unreachable?), retrying next round"; sleep "$LOOP"; done
else
  sync_once
fi
