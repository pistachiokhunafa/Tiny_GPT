#!/usr/bin/env bash
# Run ON the GPU node, inside the synced repo: venv, deps, environment record, TinyStories download + encode.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)
PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
mkdir -p docs runs
{
  echo "## GPU node (E2E Networks), recorded $(date -u +%F)"; echo '```'
  nvidia-smi; python --version
  python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda);print('device',torch.cuda.get_device_name());print('capability',torch.cuda.get_device_capability())"
  df -h .; free -g; echo "cpus: $(nproc)"; echo '```'
} > runs/node_env.md
# tokenizer comes from the laptop (checkpoints/tokenizer/bpe.json); encode here with the same code
python -u -m src.data.prepare --config configs/tokenizer.yaml --stage encode 2>&1 | tail -15
sha256sum data/train.bin data/val.bin
