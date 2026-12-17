# Notes

Decisions and surprises, one dated line each.

- 2026-12-16: Repo lives on the T7 Shield SSD (exFAT) at `/Volumes/T7 Shield/tinylm-sae`. exFAT has no symlinks, so the local venv is made with `python -m venv --copies`; `._*` files are gitignored; `core.fileMode=false`.
- 2026-12-16: Claude Code runs on the laptop (Option B); GPU work goes over SSH to the E2E node.
- 2026-12-16: Pinned tokenizers==0.23.3 (HF reference only): tokenizers 1.0 removed the trainers API needed to train the comparison BPE.
- 2026-12-16: Phase 1 data prep ran on the laptop CPU (no GPU needed); train.bin/val.bin get copied to the GPU node with rsync.
- 2026-12-16: GPU node driver is 570 (CUDA 12.8); torch 2.15 wheels need newer CUDA, so the node uses torch 2.11.0+cu128 (laptop keeps 2.15 for CPU tests).
- 2026-12-16: LR sweep: XL at 8e-3 trained unstably (final val 2.945 vs 1.629 at 2e-3). M's best two LRs (4e-3: 1.78641, 8e-3: 1.78613) are within 0.0003, so M's pick sits at the grid edge; recorded, plan unchanged.
- 2026-12-16: Phase 4 (XL): repeat-test second-half loss is only modestly below first half on uniform random tokens (13.83 -> 12.29; first half is above ln V = 8.32, i.e. confidently wrong on OOD tokens). Same top heads (3.3, 4.2, 5.5; prev-token head 2.4) on unigram-sampled tokens (10.37 -> 8.54) and real held-out text chunks (2.06 -> 1.37). Kept the CLAUDE.md protocol as the headline; added the two variants as labelled diagnostics. Reported to Vishal.
- 2026-12-16: Vishal approved XXL after the sweep. LR 2.642e-3 from the same log(lr)~log(N) fit (extrapolated beyond XL, inside the swept range); XL's 2e-3 and 4e-3 differed by 0.003 val loss, so this sits in the flat region. Runs alongside the SAEs.
- 2026-12-16: Plan change approved by Vishal: Claude labels the SAE features and picks the 5 steering features so Phase 6 runs overnight; Vishal reviews in the morning (swapped features get re-run).
- 2026-12-16: TransformerLens cross-check: trained XL weights loaded into HookedTransformer (TL 3.9.0; TL 4.0 removed HookedTransformer) reproduce our logits, max |diff| 2.24e-05 (< 1e-4).
- 2026-12-16: L1 SAEs trained 100M tokens ended at L0 3-31, well below the 10-150 targets from the 10M-token calibration (L0 kept falling with training). Added 3 L1 SAEs (lambda 1.0, 0.6, 0.35; run sae_l1_extra, otherwise identical) chosen from the final/calibration L0 ratio to cover higher L0. All L1 runs are reported.
