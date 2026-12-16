# Notes

Decisions and surprises, one dated line each.

- 2026-12-16: Repo lives on the T7 Shield SSD (exFAT) at `/Volumes/T7 Shield/tinylm-sae`. exFAT has no symlinks, so the local venv is made with `python -m venv --copies`; `._*` files are gitignored; `core.fileMode=false`.
- 2026-12-16: Claude Code runs on the laptop (Option B); GPU work goes over SSH to the E2E node.
- 2026-12-16: Pinned tokenizers==0.23.3 (HF reference only): tokenizers 1.0 removed the trainers API needed to train the comparison BPE.
- 2026-12-16: Phase 1 data prep ran on the laptop CPU (no GPU needed); train.bin/val.bin get copied to the GPU node with rsync.
