# tinylm-sae: Project Report

- **Date:** 17 December 2026
- **Repository:** github.com/pistachiokhunafa/tinylm-sae (private)
- **Status:** All six phases complete. Merged into `main`. All 67 tests pass. GPU node deleted.

---

## 1. Summary

The project has two parts:

- **The model.** A GPT-style language model written from scratch and trained on TinyStories.
- **The analysis.** A scaling study across six model sizes, a search for induction heads, sparse autoencoders (L1 vs TopK vs BatchTopK), and causal steering with the features the autoencoders learned.

Every number in this report was measured. All of them come from the files in `results/`.

---

## 2. Phase 1: Tokenizer and data

The tokenizer is a byte-level BPE with 4,096 tokens, written from scratch.

| Check | Result |
|---|---|
| Compression | 3.9506 bytes/token (Hugging Face reference: 3.9506) |
| Vocabulary overlap with HF reference | 4,094 of 4,095 merges shared |
| Round-trip on all 21,990 validation stories | 0 failures |
| Training tokens | 486,015,483 |
| Validation tokens | 4,886,647 |

---

## 3. Phase 2: Model and training (XL baseline)

The model is a GPT with RoPE, RMSNorm, SwiGLU and tied embeddings. It trains with AdamW, warm-up then cosine decay, in bf16.

| Metric | Result |
|---|---|
| Non-embedding parameters | 10,621,824 |
| Final validation loss | 1.4467 |
| Validation-loss increases | 0 of 60 evaluations |
| Throughput (NVIDIA L4) | 272,037 tokens/s |
| Peak GPU memory | 4.907 GB |
| Max logit difference vs TransformerLens | 2.24 × 10⁻⁵ |
| Resume from checkpoint | Bit-exact (difference 0.0) |

---

## 4. Phase 3: Scaling study

The learning rate was swept separately for each size, and each size then trained with its best rate.

| Size | Best LR | Final val loss | Second-seed loss |
|---|---|---|---|
| XS | 4.0e-3 | 2.0137 | 2.0100 |
| S | 4.39e-3 | 1.7570 | — |
| M | 8.0e-3* | 1.6373 | — |
| L | 3.50e-3 | 1.5381 | 1.5369 |
| XL | 2.0e-3 | 1.4467 | — |
| XXL (25M) | 2.64e-3 | 1.3636 | — |

\*M's best rate was at the edge of the grid. The rate of 4e-3 gave a loss within 0.0003 of it.

**Power-law fit:** L(N) = a·N^(−α) + c, with α = **0.234** (95% CI 0.157–0.385), a = 0.833, c = 0.969.

- Loss falls with every increase in model size.
- Seed-to-seed spread is at most 0.0037. The smallest gap between neighbouring sizes is 0.083, so the differences between sizes are real.

---

## 5. Phase 4: Induction heads

| Finding | Result |
|---|---|
| Top induction heads (XL) | 3.3, 4.2, 5.5 |
| Previous-token head | 2.4 (score 0.81) |
| Repeated random tokens: loss on first half → second half | 13.83 → 12.29 |
| Second-half loss with the top heads ablated vs random heads ablated | 12.95 vs 12.44 |
| Repeated real text: loss on first copy → second copy | 2.06 → 1.37 |
| Phase change (induction score) | 0.014 → 0.160, between ~15M and ~75M tokens |
| Top induction score, other models | L: 0.124 · XS: 0.021 · 1-layer control: 0.013 |

**Caveat:** this only partly meets the brief's success check. The gain on random-token sequences is small. The gain on real text is clear. This reporting was approved.

---

## 6. Phase 5: Sparse autoencoders

Twelve SAEs were trained on the residual stream. The score below is the share of the model's loss recovered when the SAE's reconstruction replaces the residual stream (CE recovered). Each TopK SAE is compared with the L1 SAE that has the same L0 (number of active features).

| L0 (active features) | TopK | L1 |
|---|---|---|
| 16 | 0.984 | 0.972 |
| 32 | 0.989 | 0.981 |
| 64 | 0.993 | 0.986 |
| 128 | 0.996 | 0.990 |

- **TopK beats L1 at every matched L0.**
- BatchTopK (k = 32) scores 0.989, the same as TopK.
- Dead latents: 0% in all SAEs except one L1 SAE (4.36%).

**Feature study** (TopK, k = 32): 50 features were labelled by reading their top activations.

| Label | Count |
|---|---|
| Single clear meaning | 38 |
| Mixed meaning | 8 |
| Unclear | 4 |

Of the 40 features chosen at random, 36 have a single meaning. The labels are in `results/features/topk_k32/index.md`.

---

## 7. Phase 6: Causal steering

Each feature's direction was added to the residual stream before layer 4, at increasing strength α. The control was a random direction of the same norm. The measures were written down before any generation (`results/steering_plan.md`).

| Feature | Stories with the feature's words: base → peak | Largest α where text stays readable |
|---|---|---|
| Cat (3079) | 1% → 100% (at α = 2) | 2 |
| Bugs (1879) | 2% → 100% | 4 |
| Winning (4971) | 3% → 100% (at α = 8, perplexity 5.2) | 16 |
| Sleep (5192) | 1% → 69% | 2 |
| Story ending (5581) | 0% → 11% (weak) | 4 |

- The random direction stayed at or below about 8% at every strength. The effect comes from the features themselves.
- **Ablation:** turning a feature off lowered the probability of its promoted tokens in 92–100% of the contexts where it fired.
- The readability limits are a judgement made by reading the samples, not a measured number.

---

## 8. Changes from the original plan (all approved; recorded in `docs/NOTES.md`)

1. **Bigger scaling study.** Added an XXL (25M) model as a sixth size.
2. **Extra L1 autoencoders.** Three more were trained (λ = 1.0, 0.6, 0.35), because the first ones ended up sparser than the calibration targets.
3. **Features labelled by Claude.** Claude labelled the features and chose the 5 steering features, so the steering runs could go overnight. They are awaiting review.

---

## 9. Deliverables

- **Code.** `src/` contains the tokenizer, data, model, optimiser, training, analysis, SAE and steering code.
- **Tests.** 67 tests in `tests/`, all passing.
- **Results.** `results/` holds the CSV and JSON files, the plots, samples and feature pages.
- **Write-ups.** README.md (with 4 headline plots) and EXPERIMENTS.md are both generated from the results.
- **Checkpoints.** 11 GB on the T7 Shield at `checkpoints/`. Every file matched the node's copy before the node was deleted. They are not on GitHub.
- **Pull requests.** #1–#6 are all merged into `main`.

---

## 10. Remaining

1. Review the feature labels and the 5 steering features (`results/features/topk_k32/index.md`). If a feature is swapped, only that feature's steering is re-run, which needs a new L4 node for about 15 minutes.
2. Delete the E2E API token "LLMproject". It was pasted into chat.
3. Optional: run `wandb sync` on the offline runs in `checkpoints/node_extras/wandb`.
