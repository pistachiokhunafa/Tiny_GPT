# tinylm-sae

A GPT-style language model written from scratch in PyTorch (own byte-level BPE tokenizer, model, optimizer and training loop), trained on TinyStories at six sizes from 0.4M to 25M non-embedding parameters, then studied with interpretability tools: a scaling-law fit, induction heads, sparse autoencoders (L1 vs TopK, plus BatchTopK) and causal steering with SAE features. Every number below is read from a file in `results/`; `TBD` means not measured.

## Headline results

- **Scaling:** TBD
- **Induction heads (XL):** top heads 3.3, 4.2, 5.5; repeated random tokens first/second-half loss 13.831 / 12.293; ablating the top heads raises second-half loss to 12.954 vs 12.443 for random heads.
- **SAEs:** TBD
- **Steering:** TBD

## What is written from scratch

| Component | File | Reference used only in tests |
| --- | --- | --- |
| Byte-level BPE (GPT-2 regex pre-tokenizer, merge loop, cached parallel encode) | `src/tokenizer/bpe.py` | HF `tokenizers` (compression, vocab overlap) |
| RMSNorm, RoPE, causal attention, SwiGLU, GPT with hooks | `src/model/` | `torch.nn.RMSNorm`, `F.scaled_dot_product_attention` |
| AdamW, warm-up + cosine schedule | `src/optim/` | `torch.optim.AdamW` |
| Training loop (bf16/fp16 AMP, accumulation, compile, checkpoint/resume) | `src/train.py` | — |
| L1 / TopK (+AuxK) / BatchTopK SAEs, streaming trainer, metrics | `src/sae/` | — |
| Induction analysis, scaling fits, steering | `src/analysis/`, `src/steering/` | — |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt   # GPU node: scripts/setup_node.sh
python -m pytest -q                                                    # all tests
python -m src.data.prepare --config configs/tokenizer.yaml --stage all # Phase 1: tokenizer + data/{train,val}.bin
python -m src.train --config configs/model_xl.yaml                     # Phase 2: XL baseline (one run)
python -u scripts/autopilot.py --parallel 6                            # Phase 3: LR sweep -> LR choice -> main runs
python -m src.analysis.scaling                                         # Phase 3: fits + plots
python -m src.analysis.induction --runs xl=xl_baseline xs=main_xs l=main_l   # Phase 4
python -u scripts/phase5.py                                            # Phase 5: L1 calibration, SAEs, eval, features
python -m src.steering.steer --write-plan && python -m src.steering.steer   # Phase 6
python -m src.report                                                   # this README + EXPERIMENTS.md
```

Hardware for all runs: 1× NVIDIA L4 (24 GB, bf16) on E2E Networks; tokenizer on an Apple M2 CPU.

## Results

### 1. Tokenizer

| | ours | HF `tokenizers` |
| --- | --- | --- |
| Val bytes/token | 3.9506 | 3.9506 |
| Vocab | 4096 | 4096 |

Shared vocabulary entries: 4094 of 4095. Tokens: train 486,015,483, val 4,886,647. Round-trip on every validation story: 0 failures (test).

### 2. XL baseline

10,621,824 non-embedding params, 486,014,976 tokens, final val loss **1.4467**, 0 val-loss increases across 60 evals, 272,037 tok/s, peak 4.907 GB. Samples: `results/samples_xl.md`.

![XL loss curve](results/xl_loss_curve.png)

### 3. Scaling

*Loss vs parameters: TBD*

*Loss vs compute: TBD*

LR sweep (final val loss at 20% of a pass): XS {'1e-3': 2.2919, '2e-3': 2.18693, '4e-3': 2.13351, '8e-3': 2.16504}; M {'1e-3': 1.86875, '2e-3': 1.81507, '4e-3': 1.78641, '8e-3': 1.78613}; XL {'1e-3': 1.65275, '2e-3': 1.62901, '4e-3': 1.63184, '8e-3': 2.94483}.

### 4. Induction heads

![Induction and previous-token scores (XL)](results/induction_heatmap.png)

![Induction score and loss over training](results/induction_phase_change.png)

| Model | First-half loss | Second-half loss | Top heads | Ablate top → 2nd half | Ablate random → 2nd half |
| --- | --- | --- | --- | --- | --- |
| XL | 13.831 | 12.293 | 3.3 (0.15), 4.2 (0.12), 5.5 (0.05) | 12.954 | 12.443 |

Diagnostic variants of the repeat test (not the headline protocol):

| Model | Variant | First half | Second half | Max induction score |
| --- | --- | --- | --- | --- |

### 5. Sparse autoencoders

*L0 vs CE loss recovered: TBD*

Feature labels: TBD

### 6. Steering

*Dose-response per feature vs random direction: TBD*

## What did not work / surprises

- 2026-12-16: Repo lives on the T7 Shield SSD (exFAT) at `/Volumes/T7 Shield/tinylm-sae`. exFAT has no symlinks, so the local venv is made with `python -m venv --copies`; `._*` files are gitignored; `core.fileMode=false`.
- 2026-12-16: Claude Code runs on the laptop (Option B); GPU work goes over SSH to the E2E node.
- 2026-12-16: Pinned tokenizers==0.23.3 (HF reference only): tokenizers 1.0 removed the trainers API needed to train the comparison BPE.
- 2026-12-16: Phase 1 data prep ran on the laptop CPU (no GPU needed); train.bin/val.bin get copied to the GPU node with rsync.
- 2026-12-16: GPU node driver is 570 (CUDA 12.8); torch 2.15 wheels need newer CUDA, so the node uses torch 2.11.0+cu128 (laptop keeps 2.15 for CPU tests).
- 2026-12-16: LR sweep: XL at 8e-3 trained unstably (final val 2.945 vs 1.629 at 2e-3). M's best two LRs (4e-3: 1.78641, 8e-3: 1.78613) are within 0.0003, so M's pick sits at the grid edge; recorded, plan unchanged.
- 2026-12-16: Phase 4 (XL): repeat-test second-half loss is only modestly below first half on uniform random tokens (13.83 -> 12.29; first half is above ln V = 8.32, i.e. confidently wrong on OOD tokens). Same top heads (3.3, 4.2, 5.5; prev-token head 2.4) on unigram-sampled tokens (10.37 -> 8.54) and real held-out text chunks (2.06 -> 1.37). Kept the CLAUDE.md protocol as the headline; added the two variants as labelled diagnostics. Reported to Vishal.
- 2026-12-16: Vishal approved XXL after the sweep. LR 2.642e-3 from the same log(lr)~log(N) fit (extrapolated beyond XL, inside the swept range); XL's 2e-3 and 4e-3 differed by 0.003 val loss, so this sits in the flat region. Runs alongside the SAEs.
- 2026-12-16: Plan change approved by Vishal: Claude labels the SAE features and picks the 5 steering features so Phase 6 runs overnight; Vishal reviews in the morning (swapped features get re-run).

## References

Eldan & Li 2023 (TinyStories); Karpathy's nanoGPT / nanochat / minbpe (read, not copied); Su et al. 2021 (RoFormer); Zhang & Sennrich 2019 (RMSNorm); Shazeer 2020 (GLU variants); Loshchilov & Hutter 2019 (AdamW); Kaplan et al. 2020; Hoffmann et al. 2022; Elhage et al. 2021; Olsson et al. 2022; Bricken et al. 2023; Gao et al. 2024 (https://arxiv.org/abs/2406.04093); Templeton et al. 2024; TransformerLens; SAELens; ARENA.
