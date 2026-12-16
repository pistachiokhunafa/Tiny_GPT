# CLAUDE.md: Small language model from scratch + sparse autoencoders

You are Claude Code, building this project with Vishal. Read this whole file before doing anything. It is the brief, the rules, and the experiment plan. Follow it in order, phase by phase. Do not skip a phase's tests.

---

## 0. What we are building

A GPT-style language model written from scratch in PyTorch, trained on TinyStories at several sizes (about 0.4M to 25M parameters), then studied with interpretability tools:

1. **Own tokenizer:** byte-level BPE, written by hand.
2. **Own model and training stack:** causal self-attention, RoPE, RMSNorm, SwiGLU, AdamW with warm-up, cosine LR schedule, mixed precision, checkpoint and resume.
3. **Scaling study:** 5 or 6 model sizes, validation loss against parameters, fitted power law.
4. **Induction heads:** find them, ablate them, track when they form during training.
5. **Sparse autoencoders (SAEs):** L1 against TopK on the residual stream, compared on one plot, plus labelled features.
6. **Causal steering:** prove a few SAE features cause what their labels claim.

Every component in items 1 and 2 is written by us. Library versions of the same thing (Hugging Face `tokenizers`, `torch.nn.RMSNorm`, `torch.optim.AdamW`, `F.scaled_dot_product_attention`, SAELens, TransformerLens) are used **only as references in tests**, never as the implementation.

The final deliverable is a public GitHub repo with clean code, tests, 4 headline plots, and a README that reports only measured numbers.

---

## 1. Connections and setup

Do this section first. Check each item and report its status to Vishal as a short checklist. **Never ask Vishal to paste a token into the chat.** Give them the command with a placeholder and let them run it in their own terminal.

### 1.1 Where Claude Code runs

The GPU is an **E2E Networks GPU node** (Linux, reached by SSH). Recommended setup:

- **Option A (preferred):** run Claude Code **on the GPU node itself**, inside `tmux`, so code, data and GPU are in one place and long runs survive a dropped SSH connection.
  ```bash
  ssh -i ~/.ssh/<key> <user>@<node-ip>      # username comes from E2E's node-creation email
  tmux new -s slm                            # reattach later with: tmux attach -t slm
  nvidia-smi                                 # must show the GPU
  # install Node.js + Claude Code on the node, then run `claude` inside the repo
  ```
- **Option B:** run Claude Code on the laptop. Then all GPU work goes through `ssh <alias> '...'` commands, code moves by `git push` / `git pull`, and long jobs are launched on the node inside `tmux` or with `nohup`. Set up an SSH alias in `~/.ssh/config` (e.g. `Host e2e-gpu`) so commands stay short.

Whichever option, first run and record in `docs/ENVIRONMENT.md`: `nvidia-smi`, `python --version`, `torch.__version__`, `torch.cuda.get_device_name()`, `torch.cuda.get_device_capability()`, free disk (`df -h`), RAM, CPU count.

### 1.2 MCP servers

Ask Vishal to run these in their terminal (outside Claude Code), then restart Claude Code and run `claude mcp list` to confirm.

| Server | Needed? | Why | Command (Vishal runs it) |
| --- | --- | --- | --- |
| **GitHub** (official, remote) | Yes | Create the repo, issues, PRs, read CI | `claude mcp add-json github '{"type":"http","url":"https://api.githubcopilot.com/mcp","headers":{"Authorization":"Bearer <GITHUB_PAT>"}}'` (Claude Code 2.1.1+). Older Claude Code: `claude mcp add --transport http github https://api.githubcopilot.com/mcp -H "Authorization: Bearer <GITHUB_PAT>"` |
| **Weights & Biases** (official, hosted) | Recommended | Read back run metrics and compare runs | `claude mcp add --transport http wandb https://mcp.withwandb.com/mcp --header "Authorization: Bearer <WANDB_API_KEY>"` |
| **E2E Networks** (`e2e-mcp`, **community**, not official) | Optional | See node status, GPU plans, billing | `npm install -g e2e-mcp`, then `e2e-mcp configure`. Register it with Claude Code with **`E2E_READ_ONLY=true`** set in its environment. Check the exact Claude Code registration command in its README: https://github.com/vingupta3/e2e-mcp |
| **Hugging Face** (official, remote) | Not needed | The dataset downloads with the `datasets` library | Skip unless Vishal wants it; config comes from https://huggingface.co/settings/mcp |

Notes:
- The GitHub PAT needs `repo` scope only. Use a fine-grained token limited to the project repo if possible.
- The E2E MCP is a community project. Keep it **read-only**. It has no tool for running commands on nodes; GPU work always goes through SSH (or runs locally under Option A).
- The E2E REST API needs an API key and auth token from E2E MyAccount → API. These are shown once. They go in `~/.e2e/credentials` or environment variables, never in the repo.
- If an MCP server fails to connect, continue without it and say so. Nothing in the project depends on MCP except creating the GitHub repo, which `git` + `gh` can also do.

### 1.3 Python environment (on the GPU node)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch numpy datasets tqdm wandb pytest scipy matplotlib pandas regex
pip install tokenizers transformer-lens sae-lens   # reference-only, used in tests
```

Pin exact versions in `requirements.txt` after install (`pip freeze`). Log in to W&B with `wandb login` (Vishal runs it). If W&B is not available, log to CSV in `runs/` and keep going.

### 1.4 Precision depends on the GPU

Read `torch.cuda.get_device_capability()`:
- **8.0 or higher** (A100, A30, L4, L40S, H100, RTX 30xx/40xx): use **bf16** autocast, no `GradScaler`. SDPA will use flash attention.
- **Below 8.0** (T4, V100): use **fp16** autocast **with** `GradScaler`; keep RMSNorm, softmax and the loss in fp32.

Write this as one function `get_amp_settings()` in `src/utils.py` and use it everywhere.

---

## 2. Hard rules for Claude Code

1. **E2E nodes (rule approved by Vishal on 2026-12-16, replaces the original no-touch rule).** Claude may list nodes at any time. Claude may **delete** the GPU node only after all checkpoints and results are copied to the T7 Shield and verified, and must say so in chat when it does. Claude may **create** a node only of the same type (1x L4, `GDC3.L4-25.110GB_v1`, Ubuntu 24.04 GPU image, Delhi) and only when the next phase needs a GPU. Anything else (other GPU types, volumes, resizing, billing) needs Vishal's OK first. API credentials live outside the repo in `~/.e2e/credentials` (chmod 600) and are never printed, logged or committed.
2. **Never commit secrets** (tokens, `.env`, `~/.e2e/credentials`, `wandb` keys). Add a `.gitignore` before the first commit. Never print tokens in logs.
3. **Never commit data or checkpoints.** `data/`, `checkpoints/`, `activations/` are gitignored. Small result files (CSV, JSON, PNG under 1 MB) are committed.
4. **Write it ourselves.** No copying model, tokenizer, optimizer or SAE code from nanoGPT, nanochat, minbpe, SAELens or anywhere else. Read them for understanding only. Libraries are used as test references.
5. **Report only measured numbers.** Never write an expected or guessed number into the README, results files or commit messages as if it were a result. If something is not measured yet, write `TBD`.
6. **Tests before long runs.** A phase's long run may start only after that phase's tests pass.
7. **Every long run is resumable** (checkpoint every N steps, `--resume` flag) and runs inside `tmux` or with `nohup`, writing to a log file. Never run a long job in the foreground of the Claude Code session.
8. **One experiment = one config file** in `configs/`, checked into git, and one row in `EXPERIMENTS.md`. No unrecorded runs.
9. **Never use the validation split for training, tuning the tokenizer, or picking SAE features.** Use a separate held-out slice of train for tuning where needed.
10. **Commit small and often** on a branch per phase (`phase-1-tokenizer`, ...). Open a PR into `main` when a phase's tests and success checks pass, with the results in the PR description. Ask Vishal before merging.
11. **When stuck or when a result looks wrong, stop and report** with the evidence (plot, numbers, log tail). Do not silently change the plan, the metric, or the test to make it pass.
12. Ask before deleting any file you did not create in this session.

---

## 3. Repo layout

```
tinylm-sae/
├── CLAUDE.md                 # this file
├── README.md                 # final write-up, measured numbers only
├── EXPERIMENTS.md            # one row per run: id, config, git hash, status, headline metric
├── requirements.txt
├── .gitignore                # data/, checkpoints/, activations/, runs/*/ckpt*, .env, wandb/
├── configs/
│   ├── tokenizer.yaml
│   ├── model_xs.yaml ... model_xxl.yaml
│   ├── lr_sweep/*.yaml
│   └── sae/*.yaml
├── src/
│   ├── tokenizer/bpe.py      # train, encode, decode, save, load
│   ├── data/prepare.py       # download, tokenize to uint16 memmap
│   ├── data/loader.py        # random windows from memmap
│   ├── model/layers.py       # RMSNorm, RoPE, attention, SwiGLU, Block
│   ├── model/gpt.py          # GPT model + hook system
│   ├── optim/adamw.py        # AdamW (Optimizer subclass)
│   ├── optim/schedule.py     # warm-up + cosine
│   ├── train.py              # training loop, AMP, accumulation, eval, ckpt, resume
│   ├── sample.py             # text generation
│   ├── analysis/scaling.py   # power-law fit + plots
│   ├── analysis/induction.py # induction scores, ablations, phase-change plot
│   ├── sae/sae.py            # L1 and TopK SAEs (+ AuxK)
│   ├── sae/train_sae.py      # streaming activations, shuffle buffer, training
│   ├── sae/eval_sae.py       # L0, FVU, CE recovered, dead latents
│   ├── sae/features.py       # top-activating contexts, feature reports
│   ├── steering/steer.py     # feature steering + random-direction control
│   └── utils.py              # seeding, AMP settings, logging, checkpoint io
├── tests/                    # pytest, one file per module
├── scripts/                  # shell wrappers to launch runs in tmux
├── results/                  # committed CSV/JSON + plots
└── docs/ENVIRONMENT.md, docs/NOTES.md
```

Configs are YAML loaded into Python dataclasses. Every run saves its full resolved config, git commit hash, GPU name and seed next to its outputs.

---

## 4. Phases

Each phase has: **Build**, **Tests (must pass)**, **Success check**, **Outputs**. Do phases in order. At the end of each phase, update `EXPERIMENTS.md`, commit, open a PR, and post a short summary to Vishal with the success-check numbers.

### Phase 1: BPE tokenizer and data

**Build**
1. Download TinyStories with `datasets` (`roneneldan/TinyStories`). Keep the official validation split as the test set.
2. Byte-level BPE: GPT-2-style regex pre-tokenizer (use the `regex` package), pair counting, merge loop, `encode`, `decode`, `save`, `load`. One special token `<|endoftext|>` between stories.
3. Train the tokenizer on a 20 to 50 MB slice of the training text. **Vocab size 4096.**
4. Fast encoding: cache token ids per pre-tokenized chunk (TinyStories reuses a small set of words), and encode in parallel with `multiprocessing`.
5. Write `data/train.bin` and `data/val.bin` as `uint16` memmaps, plus `data/meta.json` (vocab size, token counts, bytes per token).
6. Loader: random contiguous windows of `ctx_len + 1` tokens.

**Tests**
- Merges on a tiny hand-checkable string match expected merges.
- `decode(encode(x)) == x` for every story in the validation split (zero failures), including unicode and the special token.
- `save` then `load` gives identical encodings.
- Loader returns x, y shifted by one, correct dtype and shape.

**Success check**
- Compression (bytes per token) within about 5% of Hugging Face `tokenizers` BPE trained on the same slice with the same vocab. Report both.
- Record total train and val token counts.

**Outputs:** `results/tokenizer.json` (compression, counts, top merges), tokenizer file in `checkpoints/tokenizer/`.

### Phase 2: Model and training loop

**Build**
1. GPT model: tied token embedding and output head; N blocks of pre-norm `x + Attn(RMSNorm(x))`, `x + SwiGLU(RMSNorm(x))`; final RMSNorm. No biases. No learned positional embedding: RoPE on q and k.
2. RoPE with precomputed cos/sin tables (base 10000). RMSNorm with learned gain, eps 1e-6. SwiGLU: `W2(silu(W1 x) * W3 x)`, hidden size ≈ 8/3 × d_model rounded to a multiple of 64.
3. Attention written by hand (QKᵀ/√d, causal mask, softmax, V). A config flag switches to `F.scaled_dot_product_attention` for speed in long runs; both paths must be tested equal.
4. **Hook system** in the model from the start: a flag makes every block store (a) the residual stream entering the block, (b) attention patterns, (c) per-head outputs, and allows adding a vector to the residual at a chosen layer and ablating chosen heads. Phases 4 to 6 depend on this.
5. AdamW as a `torch.optim.Optimizer` subclass with decoupled weight decay 0.1, betas (0.9, 0.95), no decay on norms and embeddings. LR schedule: linear warm-up (about 2% of steps), cosine decay to 10% of peak. Grad clipping at 1.0.
6. Training loop: AMP per section 1.4, gradient accumulation, `torch.compile` (with a flag to turn it off), eval every K steps on a fixed set of val batches, sample generation at each eval, checkpoint every K steps with model + optimizer + scaler + RNG + step, `--resume`.
7. Logging to W&B (and CSV): train loss, val loss, LR, grad norm, tokens/sec, GPU memory.

**Main model config ("XL")**: d_model 384, 6 layers, 6 heads (head dim 64), ctx 256, vocab 4096. About 10.6M non-embedding parameters.

**Tests**
- Step-0 loss ≈ ln(4096) = 8.32 (within 0.2).
- RMSNorm matches `torch.nn.RMSNorm` to 1e-5.
- Hand-written attention matches `F.scaled_dot_product_attention(is_causal=True)` to 1e-5 (fp32).
- RoPE relative property: shifting all positions by a constant leaves q·k scores unchanged.
- Causality: changing token t leaves logits at positions < t unchanged.
- AdamW matches `torch.optim.AdamW` parameters to 1e-6 after 100 steps on a small model.
- LR schedule values at step 0, end of warm-up, middle and end are correct.
- Overfit one batch of 8 sequences to loss < 0.1.
- Checkpoint → resume gives the same loss curve as an uninterrupted run (same seed) for 50 steps.
- Hooks: stored residuals reproduce the forward pass; zero-ablating all heads in a layer changes the output.

**Success check**
- Train XL for one full pass over `train.bin`. Validation loss falls smoothly with no spikes; samples are fluent stories where names and objects stay consistent.
- Measure and record tokens/sec and peak memory.

**Outputs:** `results/xl_baseline.json`, loss curve PNG, 10 sample stories in `results/samples_xl.md`.

### Phase 3: Scaling study

**Model sizes** (non-embedding params ≈ 12 × layers × d_model²):

| Name | d_model | Layers | Heads | Non-embedding params |
| --- | --- | --- | --- | --- |
| XS | 128 | 2 | 4 | 0.4M |
| S | 160 | 4 | 5 | 1.2M |
| M | 192 | 6 | 6 | 2.7M |
| L | 256 | 6 | 8 | 4.7M |
| XL | 384 | 6 | 6 | 10.6M |
| XXL (only if GPU memory and budget allow; ask Vishal) | 512 | 8 | 8 | 25.2M |

**Experiments**
1. **LR sweep:** peak LR in {1e-3, 2e-3, 4e-3, 8e-3} on XS, M and XL, on a shorter token budget (about 20% of a full pass). Pick the best LR per size; for sizes not swept, interpolate on log(params).
2. **Main runs:** every size on the same data, same batch size in tokens, same token budget (one full pass), best LR. Save val loss every eval and checkpoints at fixed fractions of training (for Phase 4).
3. **Seeds:** a second seed for XS and L to measure noise.
4. **Fits:**
   - L(N) = a · N^(−α) + c with `scipy.optimize.curve_fit`, N = non-embedding params; bootstrap a confidence range for α.
   - Loss against compute C = 6 · N · tokens for every size from the eval logs, with the lower envelope drawn.

**Tests**
- Param count from the model matches the table formula within 5%.
- Fitting code recovers α from synthetic data with known α.

**Success check**
- Loss decreases with size at every point. If a bigger model loses to a smaller one, re-check its LR before fitting; report it if it persists.
- Seed spread is clearly smaller than the gap between neighbouring sizes.

**Outputs:** `results/scaling.csv`, `results/scaling_loss_vs_params.png` (log-log with fit), `results/scaling_loss_vs_compute.png`, fitted α with range in `results/scaling_fit.json`.

### Phase 4: Induction heads

**Experiments** (on XL, also repeat on XS and L)
1. **Repeated random tokens:** batches of 50 random tokens followed by the same 50 again. Per-position loss for the first and second halves.
2. **Induction score per head:** mean attention from position i in the second half to position i − 49 (the token after the earlier copy). Layers × heads heatmap.
3. **Previous-token score per head:** mean attention to position i − 1. Find the previous-token head that pairs with each induction head (earlier layer).
4. **Ablation:** mean-ablate each top induction head (replace its output with its mean over a batch) and measure second-half loss. Controls: 3 random heads, and the same ablation on normal TinyStories text.
5. **Phase change:** compute induction scores on every saved checkpoint of the training runs; plot max induction score and training loss against tokens seen, on the same x-axis.

**Tests**
- Control run: a small 1-layer model trained briefly should show low induction scores (induction needs 2+ layers). If it scores high, the scoring code is wrong.
- Ablation with a zero vector of the right shape gives the same output as removing the head's contribution by hand.
- Optional cross-check: load XL weights into TransformerLens `HookedTransformer` with a matching config (rotary positions, RMS norm, gated MLP, SiLU); logits must match to 1e-4. If the config does not map cleanly, document why and skip.

**Success check**
- Second-half loss far below first-half loss.
- Named induction heads whose ablation raises second-half loss much more than random-head ablation does.

**Outputs:** `results/induction_heatmap.png`, `results/induction_ablation.csv`, `results/induction_phase_change.png`, `results/induction.json`.

### Phase 5: Sparse autoencoders, L1 against TopK

**Setup**
- Model: XL (frozen). Site: residual stream entering block 4 of 6 (store the layer index in config). d_in = 384. Width 16× → 6,144 latents.
- Activations are produced **on the fly** from the frozen model through a shuffle buffer (about 1M tokens), not stored to disk. Exclude the first token position (attention sink). Normalise activations to a fixed average norm, computed once from a sample, and record the constant.

**Build**
1. `sae.py`: pre-encoder bias subtraction, encoder, decoder with unit-norm columns (re-normalise after every step and project out the gradient parallel to each column), decoder bias.
2. **L1 SAE:** ReLU latents; loss = MSE + λ · Σ |z_i| · ‖W_dec,i‖. Warm λ up linearly over the first 5% of steps.
3. **TopK SAE:** keep the k largest pre-activations, ReLU; loss = MSE + AuxK loss (Gao et al. 2024) to revive dead latents.
4. Training: Adam, LR with warm-up and decay, about 100M tokens per SAE, eval every K steps. Log L0, MSE, FVU, dead-latent share.
5. `eval_sae.py` on held-out text (a held-out train slice, not val):
   - L0 (mean active latents per token)
   - FVU (fraction of variance unexplained)
   - **CE loss recovered** = (L_zero − L_sae) / (L_zero − L_clean), where L_sae splices the reconstruction into the model, L_zero replaces the residual with zeros (also report mean-ablation)
   - Dead latents: never active over 10M tokens.

**Experiments**
- L1 sweep: 4 values of λ chosen to give L0 roughly from 10 to 150.
- TopK sweep: k ∈ {16, 32, 64, 128}.
- Bonus if everything else is done: one BatchTopK SAE (SAELens now lists L1 and TopK as legacy and recommends BatchTopK, JumpReLU and Matryoshka). Written by us, compared on the same plot.

**Feature study**
- For the best TopK SAE: top 20 activating contexts for 40 random live latents and the 10 most frequently active, with the firing token highlighted, written to `results/features/`.
- Claude labels them (plan change approved by Vishal on 2026-12-16, to finish overnight); labels are marked as Claude's and Vishal reviews them afterwards. Record how many are clearly single-meaning, mixed, or unclear.
- Activation histograms and logit effects (decoder direction × unembedding: top promoted and suppressed tokens) for each labelled feature.

**Tests**
- TopK SAE has exactly k active latents per token.
- Decoder columns have unit norm after each step.
- With k = d_in and an identity-like init, reconstruction is near perfect.
- CE-recovered code returns 1.0 when the "reconstruction" is the original activation and 0.0 for the zero ablation.
- Optional: compare metric formulas with SAELens on the same weights.

**Success check**
- One plot: L0 (x, log) against CE loss recovered (y) with one line per SAE type. Report which type is better at matched L0, whatever the answer is.
- Dead-latent share reported for every SAE.

**Outputs:** `results/sae_sweep.csv`, `results/sae_l0_vs_ce.png`, `results/features/*.md`, SAE weights in `checkpoints/sae/`.

### Phase 6: Causal steering and ablation

**Experiments**
1. Pick 5 clearly labelled features (Claude picks them, plan change approved by Vishal on 2026-12-16; Vishal reviews afterwards and any swapped feature is re-run). Examples of what to look for: sadness, a character name, dialogue/quotes, story endings.
2. **Pre-register the measures** in `results/steering_plan.md` **before** generating: for each feature, a fixed automatic measure (e.g. sadness: share of stories containing any word from a fixed list; name: share of stories using that name).
3. **Steering:** during generation, add α × (feature decoder direction) to the residual stream at the SAE's layer at every position. α ∈ {0, 2, 4, 8, 16} × the feature's mean activation when active. 100 stories per setting from a fixed set of prompts and seeds.
4. **Control:** a random direction with the same norm, same α values.
5. **Fluency:** model's own perplexity on steered text and a few samples printed per setting, so over-steering is visible.
6. **Ablation:** zero the feature in the SAE reconstruction on contexts where it fires; measure the drop in probability of its top promoted tokens.

**Tests**
- α = 0 output is identical to the unsteered model with the same seed.
- Steering hook adds exactly the intended vector at the intended layer.

**Success check**
- Dose-response plot per feature: the measure rises with α for the feature and stays flat for the random direction.
- Report the largest α that still gives readable stories.

**Outputs:** `results/steering.csv`, `results/steering_dose_response.png`, `results/steering_samples.md`.

---

## 5. Logging and record keeping

- **W&B project:** `tinylm-sae`. Group runs by phase; tag with config name and git hash. If W&B is down, CSV in `runs/<run_id>/metrics.csv`.
- **`EXPERIMENTS.md`:** one row per run: run id, phase, config path, git hash, GPU, seed, status (planned / running / done / failed), headline metric, link to W&B run.
- **`docs/NOTES.md`:** decisions and surprises in one line each, dated (e.g. "LR 8e-3 diverged on XL, dropped").
- Each run folder `runs/<run_id>/` holds `config.yaml`, `metrics.csv`, `train.log`, `samples.md`. Checkpoints in `checkpoints/<run_id>/`.
- Plots: matplotlib, labelled axes with units, log scales where noted, saved at 150 dpi to `results/`.

---

## 6. README (final)

Sections: one-paragraph summary; what is written from scratch; setup and how to reproduce each phase with one command each; results with the 4 headline plots (scaling law, induction heatmap + phase change, SAE L0 vs CE recovered, steering dose-response); a table of example features; what did not work; references. Every number in it comes from a file in `results/`.

---

## 7. References (read for understanding, do not copy code)

- TinyStories: Eldan and Li, 2023. Dataset `roneneldan/TinyStories` on Hugging Face.
- nanoGPT (https://github.com/karpathy/nanoGPT), deprecated by its author in Nov 2025 but still a clear short GPT; nanochat (https://github.com/karpathy/nanochat) is its current successor.
- Karpathy's minbpe (BPE reference).
- RoFormer (Su et al. 2021), RMSNorm (Zhang and Sennrich 2019), GLU Variants Improve Transformer (Shazeer 2020), Decoupled Weight Decay / AdamW (Loshchilov and Hutter 2019).
- Scaling Laws for Neural Language Models (Kaplan et al. 2020); Training Compute-Optimal LLMs / Chinchilla (Hoffmann et al. 2022).
- A Mathematical Framework for Transformer Circuits (Elhage et al. 2021); In-context Learning and Induction Heads (Olsson et al. 2022).
- Towards Monosemanticity (Bricken et al. 2023); Scaling and Evaluating Sparse Autoencoders (Gao et al. 2024, https://arxiv.org/abs/2406.04093); Scaling Monosemanticity (Templeton et al. 2024).
- TransformerLens 3.0 (April 2026): `HookedTransformer` still supported through 3.x; new `TransformerBridge` wraps Hugging Face models.
- SAELens 6.x (`pip install sae-lens`, docs https://decoderesearch.github.io/SAELens/): reference for SAE losses and metrics.
- ARENA curriculum (Callum McDougall): exercises on transformers, induction heads and SAEs; good for getting unstuck.

---

## 8. How to start (first session)

1. Read this file. Run the checks in section 1 and report the status checklist to Vishal (GPU, Python, MCP servers, W&B, disk).
2. Create the GitHub repo `tinylm-sae` (private until Vishal says public), add `.gitignore`, `requirements.txt`, this file, empty `EXPERIMENTS.md`, and the folder layout.
3. Start Phase 1 on branch `phase-1-tokenizer`.
