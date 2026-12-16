# Notes

Decisions and surprises, one dated line each.

- 2026-12-16: Repo lives on the T7 Shield SSD (exFAT) at `/Volumes/T7 Shield/tinylm-sae`. exFAT has no symlinks, so the local venv is made with `python -m venv --copies`; `._*` files are gitignored; `core.fileMode=false`.
- 2026-12-16: Claude Code runs on the laptop (Option B); GPU work goes over SSH to the E2E node.
- 2026-12-16: Pinned tokenizers==0.23.3 (HF reference only): tokenizers 1.0 removed the trainers API needed to train the comparison BPE.
- 2026-12-16: Phase 1 data prep ran on the laptop CPU (no GPU needed); train.bin/val.bin get copied to the GPU node with rsync.
- 2026-12-16: GPU node driver is 570 (CUDA 12.8); torch 2.15 wheels need newer CUDA, so the node uses torch 2.11.0+cu128 (laptop keeps 2.15 for CPU tests).
- 2026-12-16: LR sweep: XL at 8e-3 trained unstably (final val 2.945 vs 1.629 at 2e-3). M's best two LRs (4e-3: 1.78641, 8e-3: 1.78613) are within 0.0003, so M's pick sits at the grid edge; recorded, plan unchanged.
