<div align="center">

# tinylm-sae

**A small GPT built from scratch, scaled from 0.4M to 25M parameters, then opened up:**  
**scaling laws · induction heads · sparse autoencoders · feature steering**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/pytorch-2.x-EE4C2C?logo=pytorch&logoColor=white) ![Dataset](https://img.shields.io/badge/data-TinyStories-8A6E4B) ![Tests](https://img.shields.io/badge/tests-pytest-2F6F62) ![GPU](https://img.shields.io/badge/trained%20on-1%C3%97%20NVIDIA%20L4-76B900?logo=nvidia&logoColor=white) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Results](#results-at-a-glance) · [Playground](#-story-playground) · [Findings](#findings) · [From scratch](#what-is-written-from-scratch) · [Reproduce](#reproduce)

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/playground-compare-dark.png"><img alt="The same story start written by all six model sizes" src="docs/assets/playground-compare-light.png" width="860"></picture>

<sub>The story playground: one story start, written by every model size from XS (0.4M) to XXL (25M).</sub>

</div>

Everything here (the BPE tokenizer, the transformer, AdamW, the training loop, the sparse autoencoders and the analysis code) is written from scratch in PyTorch and trained on [TinyStories](https://arxiv.org/abs/2305.07759). Reference libraries appear only in tests. **Every number in this README is read from a file in [`results/`](results/) by `python -m src.report`**; `TBD` means not measured.

## Results at a glance

| | Question | Measured answer |
| :-: | --- | --- |
| 🔤 | Does the hand-written tokenizer match a reference? | **3.9506** bytes/token vs 3.9506 for HF `tokenizers`; lossless on all validation stories |
| 🧠 | Does the model train cleanly? | XL (10.6M) reaches val loss **1.4467**, 0 val-loss rises in 60 evals, 272k tok/s on one L4 |
| 📈 | Does loss follow a power law in size? | α = **0.234** (95% CI 0.157–0.385) over 6 sizes; val loss 2.014 (XS) → 1.364 (XXL) |
| 🔁 | Do induction heads form? | Yes in XL: heads 3.3, 4.2; score 0.014 → **0.160** during training |
| 🧩 | TopK or L1 sparse autoencoder? | **TopK** wins at every matched L0: e.g. L0 32, CE recovered 0.989 vs 0.981 |
| 🎛️ | Can one feature steer the story? | Cat character: **1% → 100%** of stories; same-size random direction ≤ 8% |

## ✨ Story playground

A local web page for writing with the trained models. It runs on a laptop CPU and needs the checkpoints in `checkpoints/`.

```bash
python -m src.web.server    # then open http://127.0.0.1:8765
```

- **Write:** type a story start and watch it stream in.
- **Compare sizes:** the same start, written by all six models side by side.
- **Steer:** push one sparse-autoencoder feature (Cat, Bugs, Winning, Sleep, Ending) inside the XL model.

<div align="center">

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/playground-steering-dark.png"><img alt="Plain XL story above, Cat-steered XL story below" src="docs/assets/playground-steering-light.png" width="760"></picture>

<sub>Same start and seed, XL model. Top: plain. Bottom: the Cat feature added at strength 2. One sample, not a measurement; the measured effect is in <a href="#6-causal-steering">Steering</a>.</sub>

</div>

The models continue stories; they do not answer questions or follow instructions. Some output contains garbled quote marks (`â€œ`) copied from the training data.

## Findings

### 1. Tokenizer

| | ours | HF `tokenizers` |
| --- | --- | --- |
| Val bytes/token | 3.9506 | 3.9506 |
| Vocab | 4096 | 4096 |

Shared vocabulary entries: 4094 of 4095. Tokens: train 486,015,483, val 4,886,647. Round-trip on every validation story: 0 failures (test).

### 2. XL baseline

10,621,824 non-embedding parameters, 486,014,976 tokens, final val loss **1.4467**, 0 val-loss increases across 60 evals, 272,037 tok/s, peak 4.907 GB. Samples: [`results/samples_xl.md`](results/samples_xl.md).

![XL loss curve](results/xl_loss_curve.png)

### 3. Scaling

Fit L(N) = a·N^(−α) + c: **α = 0.234** (bootstrap 95% range 0.157–0.385), c = 0.969 nats, 6 sizes. Loss falls with size at every step: yes. Seed spread ≤ 0.0037, far below the smallest neighbour gap (0.083).

<p align="center">
  <img src="results/scaling_loss_vs_params.png" alt="Loss vs parameters" width="49%">
  <img src="results/scaling_loss_vs_compute.png" alt="Loss vs compute" width="49%">
</p>

| Size | Non-embedding params | Peak LR | Final val loss |
| --- | --: | --: | --: |
| **XS** | 377,472 | 0.004 | 2.0137 |
| **S** | 1,271,200 | 0.00439 | 1.7570 |
| **M** | 2,656,704 | 0.008 | 1.6373 |
| **L** | 4,820,224 | 0.0035 | 1.5381 |
| **XL** | 10,621,824 | 0.002 | 1.4467 |
| **XXL** | 24,912,384 | 0.00264 | 1.3636 |

<details>
<summary>All runs, seeds and the learning-rate sweep</summary>

| Run | Size | Seed | Non-embedding params | LR | Final val loss |
| --- | --- | --- | --: | --: | --: |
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

</details>

### 4. Induction heads

XL has induction heads 3.3, 4.2, 5.5. Their score rises from 0.014 at 2M tokens to 0.160 by 146M. Ablating them raises second-half loss on repeated random tokens to 12.954, vs 12.443 for random heads. On repeated real text the loss drops 2.060 → 1.368.

> **Caveat:** on repeated *random* tokens the drop is small (13.831 → 12.293), so the brief's success check is only partly met.

<p align="center">
  <img src="results/induction_heatmap.png" alt="Induction and previous-token scores (XL)" width="49%">
  <img src="results/induction_phase_change.png" alt="Induction score and loss over training" width="49%">
</p>

<details>
<summary>Per-model repeat test and diagnostic variants</summary>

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

</details>

### 5. Sparse autoencoders

6,144-latent SAEs on the XL residual stream entering block 4. At matched L0 (L1 interpolated in log L0), CE loss recovered:

| L0 | TopK | L1 |
| --: | --: | --: |
| 16 | **0.984** | 0.972 |
| 32 | **0.989** | 0.981 |
| 64 | **0.993** | 0.986 |
| 128 | **0.996** | 0.990 |

TopK is higher at every matched L0. Dead latents: 0% for every TopK SAE, at most 4.4% overall.

<p align="center"><img src="results/sae_l0_vs_ce.png" alt="L0 vs CE loss recovered" width="60%"></p>

<details>
<summary>All 12 SAEs</summary>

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

</details>

**Feature study** (`topk_k32`, 50 latents): 38 single-meaning, 8 mixed, 4 unclear. Labels by Claude (not yet reviewed by Vishal); full list in [`results/features/topk_k32/index.md`](results/features/topk_k32/index.md).

<details>
<summary>First 15 labelled features</summary>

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

</details>

### 6. Causal steering

Add α × (mean activation) × the feature's decoder direction to the XL residual stream before block 4, and count stories containing the feature's words (100 stories per setting; measures fixed in [`results/steering_plan.md`](results/steering_plan.md) before generating).

| Feature | Base rate | Peak (α) | Random direction, max | Largest readable α |
| --- | --: | --: | --: | --: |
| story ending | 0% | **11%** (4) | 0% | 4 |
| cat character | 1% | **100%** (2) | 1% | 2 |
| bugs and spiders | 2% | **100%** (4) | 2% | 4 |
| winning a contest | 3% | **100%** (8) | 4% | 16 |
| falling asleep | 1% | **69%** (2) | 8% | 2 |

Readability is a judgement from reading the samples, not a measurement.

<p align="center"><img src="results/steering_dose_response.png" alt="Dose-response per feature vs random direction" width="100%"></p>

<details>
<summary>Full dose-response table and ablation</summary>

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

Feature ablation (zeroing the feature in the SAE reconstruction where it fires; probability of its top-10 promoted tokens):

| Latent | Contexts | P with | P without | Mean drop |
| --- | --- | --- | --- | --- |
| 5581 | 200 | 0.012 | 0.004 | 0.007 |
| 3079 | 200 | 0.071 | 0.051 | 0.020 |
| 1879 | 200 | 0.003 | 0.002 | 0.001 |
| 4971 | 200 | 0.026 | 0.023 | 0.003 |
| 5192 | 200 | 0.071 | 0.049 | 0.022 |

</details>

## What is written from scratch

| Component | File | Reference used only in tests |
| --- | --- | --- |
| Byte-level BPE (GPT-2 regex pre-tokenizer, merge loop, cached parallel encode) | [`src/tokenizer/bpe.py`](src/tokenizer/bpe.py) | HF `tokenizers` (compression, vocab overlap) |
| RMSNorm, RoPE, causal attention, SwiGLU, GPT with hooks | [`src/model/`](src/model/) | `torch.nn.RMSNorm`, `F.scaled_dot_product_attention`, TransformerLens |
| AdamW, warm-up + cosine schedule | [`src/optim/`](src/optim/) | `torch.optim.AdamW` |
| Training loop (bf16/fp16 AMP, accumulation, compile, checkpoint/resume) | [`src/train.py`](src/train.py) | — |
| L1 / TopK (+AuxK) / BatchTopK SAEs, streaming trainer, metrics | [`src/sae/`](src/sae/) | — |
| Induction analysis, scaling fits, steering | [`src/analysis/`](src/analysis/), [`src/steering/`](src/steering/) | — |
| Story playground (stdlib HTTP server + one page) | [`src/web/`](src/web/) | — |

<details>
<summary>Repository layout</summary>

```text
configs/      YAML for every run (tokenizer, LR sweep, main sizes, SAEs, steering)
src/          tokenizer · data · model · optim · train · analysis · sae · steering · web · report
scripts/      run queue, autopilot, node setup, result sync and checkpoint backup
tests/        pytest suite (tokenizer, loader, model, optimizer, training, SAEs, steering, TransformerLens)
results/      every measured number and plot used in this README
docs/         dated decisions (NOTES.md) and README screenshots
REPORT.md     project report (also REPORT.pdf)
EXPERIMENTS.md  one row per run
LICENSE       MIT
```

</details>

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

Hardware for all runs: 1× NVIDIA L4 (24 GB, bf16) on E2E Networks; tokenizer on an Apple M2 CPU. Checkpoints and data are not in the repo.

## What did not work / surprises

<details>
<summary>11 dated notes from docs/NOTES.md</summary>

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

</details>

## References

Eldan & Li 2023 (TinyStories); Karpathy's nanoGPT / nanochat / minbpe (read, not copied); Su et al. 2021 (RoFormer); Zhang & Sennrich 2019 (RMSNorm); Shazeer 2020 (GLU variants); Loshchilov & Hutter 2019 (AdamW); Kaplan et al. 2020; Hoffmann et al. 2022; Elhage et al. 2021; Olsson et al. 2022; Bricken et al. 2023; Gao et al. 2024 (https://arxiv.org/abs/2406.04093); Templeton et al. 2024; TransformerLens; SAELens; ARENA.

## License

[MIT](LICENSE) © 2026 Vishal Kumar. TinyStories is a separate dataset with its own license.
