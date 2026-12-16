#!/usr/bin/env bash
# Run ON THE LAPTOP. Mirror the node's checkpoints/ (models, SAEs, tokenizer) to this repo's checkpoints/
# on the T7 Shield (gitignored). Skips *.tmp files that are being written.
#   scripts/backup_checkpoints.sh [ssh-host]            one pass
#   LOOP=1800 scripts/backup_checkpoints.sh e2e-gpu     every 30 minutes
#   VERIFY=1 scripts/backup_checkpoints.sh e2e-gpu      compare sha256 of every file on both sides
set -uo pipefail
cd "$(dirname "$0")/.."
HOST="${1:-e2e-gpu}"
once() {
  rsync -a --partial --exclude '*.tmp' "$HOST":~/tinylm-sae/checkpoints/ checkpoints/ \
    && echo "$(date '+%H:%M:%S') checkpoints mirrored ($(du -sh checkpoints | cut -f1))"
}
if [ -n "${VERIFY:-}" ]; then
  ssh "$HOST" 'cd ~/tinylm-sae && find checkpoints -type f ! -name "*.tmp" -print0 | sort -z | xargs -0 sha256sum' > /tmp/remote_ck.sha
  (find checkpoints -type f ! -name '*.tmp' ! -name '._*' -print0 | sort -z | xargs -0 shasum -a 256) > /tmp/local_ck.sha
  if diff <(sort -k2 /tmp/remote_ck.sha) <(sort -k2 /tmp/local_ck.sha) >/dev/null; then
    echo "VERIFIED: $(wc -l < /tmp/remote_ck.sha) checkpoint files identical on node and SSD"
  else
    echo "MISMATCH:"; diff <(sort -k2 /tmp/remote_ck.sha) <(sort -k2 /tmp/local_ck.sha) | head; exit 1
  fi
elif [ -n "${LOOP:-}" ]; then
  while true; do once || echo "$(date '+%H:%M:%S') backup failed, retrying next round"; sleep "$LOOP"; done
else
  once
fi
