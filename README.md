# tinylm-sae

A GPT-style language model written from scratch in PyTorch (own byte-level BPE tokenizer, model, optimizer and training loop), trained on TinyStories at six sizes from 0.4M to 25M non-embedding parameters, then studied with interpretability tools: a scaling-law fit, induction heads, sparse autoencoders (L1 vs TopK, plus BatchTopK) and causal steering with SAE features. Every number below is read from a file in `results/`; `TBD` means not measured.

## Headline results

- **Scaling:** L(N) = a·N^(−α) + c with α = 0.234 (bootstrap 95% range 0.157–0.385), c = 0.969 nats, from 6 sizes; loss falls with size at every point: yes; seed spread ≤ 0.0037 vs neighbour gaps ≥ 0.083.
- **Induction heads (XL):** top heads 3.3, 4.2, 5.5; repeated random tokens first/second-half loss 13.831 / 12.293; ablating the top heads raises second-half loss to 12.954 vs 12.443 for random heads; on repeated real held-out text the loss drops 2.060 → 1.368; max induction score 0.014 at 2M tokens → 0.160 by 146M.
- **SAEs (6,144 latents, XL residual, block 4):** at matched L0, CE loss recovered is L0 16: TopK 0.984 vs L1 0.972; L0 32: TopK 0.989 vs L1 0.981; L0 64: TopK 0.993 vs L1 0.986; L0 128: TopK 0.996 vs L1 0.990 (TopK higher at every matched L0; L1 interpolated in log L0). Dead latents: 0% for every TopK SAE, at most 4.4% overall.
- **Steering (share of 100 stories with the feature's words, α=0 → best α):** story ending 0.00 → 0.11 at α=4 (random ≤ 0.00); cat character 0.01 → 1.00 at α=2 (random ≤ 0.01); bugs and spiders 0.02 → 1.00 at α=4 (random ≤ 0.02); winning a contest 0.03 → 1.00 at α=8 (random ≤ 0.04); falling asleep 0.01 → 0.69 at α=2 (random ≤ 0.08).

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

## Try it: story playground

A local web page for writing stories with the trained models (needs the checkpoints in `checkpoints/`; runs on a laptop CPU):

```bash
python -m src.web.server    # then open http://127.0.0.1:8765
```

Pick a model size (XS to XXL), compare all six sizes on the same story start, or steer the XL model with one of the five Phase 6 features. The models continue stories; they do not answer questions.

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

![Loss vs parameters](results/scaling_loss_vs_params.png)

![Loss vs compute](results/scaling_loss_vs_compute.png)

| Run | Size | Seed | Non-embedding params | LR | Final val loss |
| --- | --- | --- | --- | --- | --- |
| main_xs | XS | 0 | 377,472 | 0.004 | 2.0137 |
| main_xs_seed1 | XS | 1 | 377,472 | 0.004 | 2.0100 |
| main_s | S | 0 | 1,271,200 | 0.00439 | 1.7570 |
| main_m | M | 0 | 2,656,704 | 0.008 | 1.6373 |
| main_l | L | 0 | 4,820,224 | 0.0035 | 1.5381 |
| main_l_seed1 | L | 1 | 4,820,224 | 0.0035 | 1.5369 |
| xl_baseline | XL | 0 | 10,621,824 | 0.002 | 1.4467 |
| main_xxl | XXL | 0 | 24,912,384 | 0.00264 | 1.3636 |

Seed spread: {'xs': 0.003689999999999749, 'l': 0.0012400000000001299}; neighbour gaps: {'xs->s': 0.2567, 's->m': 0.1197, 'm->l': 0.0992, 'l->xl': 0.0914, 'xl->xxl': 0.0831}.

LR sweep (final val loss at 20% of a pass): XS {'1e-3': 2.2919, '2e-3': 2.18693, '4e-3': 2.13351, '8e-3': 2.16504}; M {'1e-3': 1.86875, '2e-3': 1.81507, '4e-3': 1.78641, '8e-3': 1.78613}; XL {'1e-3': 1.65275, '2e-3': 1.62901, '4e-3': 1.63184, '8e-3': 2.94483}.

### 4. Induction heads

![Induction and previous-token scores (XL)](results/induction_heatmap.png)

![Induction score and loss over training](results/induction_phase_change.png)

| Model | First-half loss | Second-half loss | Top heads | Ablate top → 2nd half | Ablate random → 2nd half |
| --- | --- | --- | --- | --- | --- |
| XL | 13.831 | 12.293 | 3.3 (0.15), 4.2 (0.12), 5.5 (0.05) | 12.954 | 12.443 |
| XS | 14.658 | 14.023 | 1.2 (0.02), 0.1 (0.00), 0.2 (0.00) | 13.949 | 13.663 |
| L | 14.462 | 13.255 | 2.4 (0.12), 2.6 (0.04), 5.7 (0.04) | 13.544 | 13.228 |

Diagnostic variants of the repeat test (not the headline protocol):

| Model | Variant | First half | Second half | Max induction score |
| --- | --- | --- | --- | --- |
| XL | uniform_random | 13.831 | 12.293 | 0.146 |
| XL | unigram_random | 10.371 | 8.535 | 0.159 |
| XL | real_text_chunk | 2.060 | 1.368 | 0.180 |
| XS | uniform_random | 14.658 | 14.023 | 0.021 |
| XS | unigram_random | 11.342 | 11.137 | 0.019 |
| XS | real_text_chunk | 2.668 | 2.008 | 0.052 |
| L | uniform_random | 14.462 | 13.255 | 0.124 |
| L | unigram_random | 10.891 | 9.684 | 0.082 |
| L | real_text_chunk | 2.133 | 1.538 | 0.087 |

### 5. Sparse autoencoders

![L0 vs CE loss recovered](results/sae_l0_vs_ce.png)

| SAE | Kind | k / λ | L0 | FVU | CE recovered (zero) | CE recovered (mean) | Dead latents |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l1_L0target10 | l1 | 6.115286 | 3.2 | 0.464 | 0.801 | 0.727 | 0.0% |
| l1_L0target30 | l1 | 3.424742 | 7.9 | 0.228 | 0.947 | 0.927 | 4.4% |
| l1_L0target70 | l1 | 2.129965 | 15.2 | 0.168 | 0.972 | 0.961 | 0.1% |
| l1_L0target150 | l1 | 1.374931 | 30.7 | 0.135 | 0.980 | 0.973 | 0.0% |
| topk_k16 | topk | 16 | 16.0 | 0.125 | 0.984 | 0.977 | 0.0% |
| topk_k32 | topk | 32 | 32.0 | 0.102 | 0.989 | 0.984 | 0.0% |
| topk_k64 | topk | 64 | 64.0 | 0.079 | 0.993 | 0.990 | 0.0% |
| topk_k128 | topk | 128 | 128.0 | 0.051 | 0.996 | 0.994 | 0.0% |
| batchtopk_k32 | batchtopk | 32 | 32.2 | 0.099 | 0.989 | 0.985 | 0.0% |
| l1_lam1 | l1 | 1.0 | 56.6 | 0.114 | 0.985 | 0.980 | 0.0% |
| l1_lam0.6 | l1 | 0.6 | 157.1 | 0.080 | 0.991 | 0.987 | 0.0% |
| l1_lam0.35 | l1 | 0.35 | 385.9 | 0.050 | 0.995 | 0.993 | 0.0% |

Feature study (`topk_k32`, 50 latents): 38 single-meaning, 8 mixed, 4 unclear. Labels by Claude (not yet reviewed by Vishal).

| Latent | Label | Verdict | Example (firing token in **[ ]**) |
| --- | --- | --- | --- |
| 16 | story boundary: <|endoftext|> before a new story | single |  check the weather before playing outside.**[]**Once upon a time, there |
| 100 | 'done/do' in an angry adult's 'What have you done?' | single | l and Anna and Ben. She was very angry and sad. She said, "What have you**[ done]**? You broke everything! You |
| 135 | 'if/why' introducing a question after 'asked' | single |  tightly and asked**[ if]** she could stay with her all |
| 206 | 'of' in 'some of' | single |  helping the flowers get better."⏎⏎Sam watched as Lucy brushed away some**[ of]** the dead leaves that were on |
| 250 | word-internal pieces of rarer words (com-f-y, ex-amp-le) | mixed |  He was three years old. He loved to sleep in his own bed which was smooth and com**[f]**y. Every night he sle |
| 460 | person/animal revealed after 'It was the ...' | single |  on the jeep. They are happy and proud.⏎⏎But the jeep is not theirs. It is Mr.**[ Lee]**'s jeep. He is the |
| 493 | garbled opening quote before 'Let's' (+ 'Of course') | mixed |  lot of fun!â€ said Andy with a smile.⏎⏎Sam smiled too. â€**[œLetâ]**€™s pretend together forever! |
| 548 | 'there' in 'many animals there' | single |  They saw many animals**[ there]**. They saw pigs, |
| 1070 | full stop after the protagonist's name in the opening ('named Tim.') | single |  day at the park with her family.Once upon a time, there was a little girl named Sue**[.]** She had a toy asht |
| 1077 | verb 'pet' (petting an animal) | single |  they are so pretty and funny!" Tom said, smiling. "Can we go inside and**[ pet]** them?"⏎⏎Lila shook |
| 1647 | noun being chosen ('a different stone', 'choose one balloon') | single | e money. The balloon man smiled and said, "Here you go. You can choose one**[ balloon]** each. But be careful. |
| 1697 | 'Let' in dialogue 'Let's ...' | single |  asked.⏎⏎"Maybe we can.**[ Let]**'s go and see if his |
| 1839 | 'it' in 'show it to her friends' | single | e coloured it a bright pink. She was so proud of her creation and couldn't wait to show**[ it]** to her mom.⏎⏎ |
| 1879 | bugs and spiders | single | im and Sam were friends who liked to play outside. One day, they saw a big**[ bug]** with many legs and a wide |
| 2414 | word piece 'und' in 'laundry' | single | s' owner and asked about the pants. The owner said she found them in the la**[und]**ry basket and washed them. |

### 6. Steering

![Dose-response per feature vs random direction](results/steering_dose_response.png)

| Feature | Direction | α | Measure | Perplexity |
| --- | --- | --- | --- | --- |
| story ending (5581) | feature | 0 | 0.00 | 2.90 |
| story ending (5581) | feature | 2 | 0.04 | 3.23 |
| story ending (5581) | feature | 4 | 0.11 | 4.51 |
| story ending (5581) | feature | 8 | 0.09 | 20.32 |
| story ending (5581) | feature | 16 | 0.00 | 290.76 |
| story ending (5581) | random | 0 | 0.00 | 2.90 |
| story ending (5581) | random | 2 | 0.00 | 3.09 |
| story ending (5581) | random | 4 | 0.00 | 3.96 |
| story ending (5581) | random | 8 | 0.00 | 12.65 |
| story ending (5581) | random | 16 | 0.00 | 234.59 |
| cat character (3079) | feature | 0 | 0.01 | 2.90 |
| cat character (3079) | feature | 2 | 1.00 | 5.13 |
| cat character (3079) | feature | 4 | 0.67 | 47.06 |
| cat character (3079) | feature | 8 | 0.00 | 2079.88 |
| cat character (3079) | feature | 16 | 0.00 | 1964.89 |
| cat character (3079) | random | 0 | 0.01 | 2.90 |
| cat character (3079) | random | 2 | 0.00 | 4.21 |
| cat character (3079) | random | 4 | 0.00 | 28.74 |
| cat character (3079) | random | 8 | 0.00 | 1344.45 |
| cat character (3079) | random | 16 | 0.00 | 4183.91 |
| bugs and spiders (1879) | feature | 0 | 0.02 | 2.90 |
| bugs and spiders (1879) | feature | 2 | 0.75 | 3.60 |
| bugs and spiders (1879) | feature | 4 | 1.00 | 9.06 |
| bugs and spiders (1879) | feature | 8 | 1.00 | 42.02 |
| bugs and spiders (1879) | feature | 16 | 1.00 | 157.05 |
| bugs and spiders (1879) | random | 0 | 0.02 | 2.90 |
| bugs and spiders (1879) | random | 2 | 0.00 | 3.37 |
| bugs and spiders (1879) | random | 4 | 0.00 | 5.23 |
| bugs and spiders (1879) | random | 8 | 0.00 | 20.90 |
| bugs and spiders (1879) | random | 16 | 0.00 | 411.47 |
| winning a contest (4971) | feature | 0 | 0.03 | 2.90 |
| winning a contest (4971) | feature | 2 | 0.15 | 2.99 |
| winning a contest (4971) | feature | 4 | 0.67 | 3.39 |
| winning a contest (4971) | feature | 8 | 1.00 | 5.18 |
| winning a contest (4971) | feature | 16 | 1.00 | 20.24 |
| winning a contest (4971) | random | 0 | 0.03 | 2.90 |
| winning a contest (4971) | random | 2 | 0.04 | 2.91 |
| winning a contest (4971) | random | 4 | 0.03 | 3.16 |
| winning a contest (4971) | random | 8 | 0.03 | 4.18 |
| winning a contest (4971) | random | 16 | 0.00 | 113.79 |
| falling asleep (5192) | feature | 0 | 0.01 | 2.90 |
| falling asleep (5192) | feature | 2 | 0.69 | 7.03 |
| falling asleep (5192) | feature | 4 | 0.39 | 118.56 |
| falling asleep (5192) | feature | 8 | 0.38 | 1854.55 |
| falling asleep (5192) | feature | 16 | 0.41 | 3858.69 |
| falling asleep (5192) | random | 0 | 0.01 | 2.90 |
| falling asleep (5192) | random | 2 | 0.06 | 4.02 |
| falling asleep (5192) | random | 4 | 0.08 | 12.67 |
| falling asleep (5192) | random | 8 | 0.02 | 150.65 |
| falling asleep (5192) | random | 16 | 0.00 | 1423.20 |

Largest alpha that still gives readable stories (judged by Claude from the samples): 5581 story ending α=4, 3079 cat character α=2, 1879 bugs and spiders α=4, 4971 winning a contest α=16, 5192 falling asleep α=2.

Feature ablation (zeroing the feature in the SAE reconstruction where it fires; probability of its top-10 promoted tokens):

| Latent | Contexts | P with | P without | Mean drop |
| --- | --- | --- | --- | --- |
| 5581 | 200 | 0.012 | 0.004 | 0.007 |
| 3079 | 200 | 0.071 | 0.051 | 0.020 |
| 1879 | 200 | 0.003 | 0.002 | 0.001 |
| 4971 | 200 | 0.026 | 0.023 | 0.003 |
| 5192 | 200 | 0.071 | 0.049 | 0.022 |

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
- 2026-12-16: TransformerLens cross-check: trained XL weights loaded into HookedTransformer (TL 3.9.0; TL 4.0 removed HookedTransformer) reproduce our logits, max |diff| 2.24e-05 (< 1e-4).
- 2026-12-16: L1 SAEs trained 100M tokens ended at L0 3-31, well below the 10-150 targets from the 10M-token calibration (L0 kept falling with training). Added 3 L1 SAEs (lambda 1.0, 0.6, 0.35; run sae_l1_extra, otherwise identical) chosen from the final/calibration L0 ratio to cover higher L0. All L1 runs are reported.

## References

Eldan & Li 2023 (TinyStories); Karpathy's nanoGPT / nanochat / minbpe (read, not copied); Su et al. 2021 (RoFormer); Zhang & Sennrich 2019 (RMSNorm); Shazeer 2020 (GLU variants); Loshchilov & Hutter 2019 (AdamW); Kaplan et al. 2020; Hoffmann et al. 2022; Elhage et al. 2021; Olsson et al. 2022; Bricken et al. 2023; Gao et al. 2024 (https://arxiv.org/abs/2406.04093); Templeton et al. 2024; TransformerLens; SAELens; ARENA.
