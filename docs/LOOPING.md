# Looping experiment (weight sharing across depth)

Idea from *ConvNets Beat Transformers in Parameter-Matched Looped Vision Models* (Yang, Moon, Bhattad, Dec 2026,
arXiv 2612.37755, https://looped-convnext.github.io/): reuse a few blocks for several passes, so depth and FLOPs
stay the same while parameters drop. Their findings that matter here: looping the **middle** blocks keeps helping
past 3 passes, looping **all** blocks hurts, and at a fixed budget 3 blocks x 3 passes beat 1 block x 9.
Older language-model versions of the idea: Universal Transformers (Dehghani et al. 2019), ALBERT (Lan et al. 2020).

## Code change

`GPTConfig.layer_map`: one entry per block application, naming which unique block runs there.
`n_layers` still counts applications, so hooks, caches, induction scores and SAE sites are keyed by depth
position (pass), not by block. Default `None` = the old unshared model; every existing config is unchanged.
Tests: `tests/test_looping.py` (params counted once, forward equals a manual unroll, hooks per pass,
ablating one pass leaves earlier passes untouched, shared weights get gradient).

## Runs (all: TinyStories, one full pass = 486M tokens, batch 32,768 tokens, same schedule as Phase 3)

| Config | Blocks used | Unique params | FLOPs vs XL | Question |
| --- | --- | --- | --- | --- |
| `xl_baseline` (done) | 0 1 2 3 4 5 | 10.62M | 1 | reference, val loss 1.4467 |
| `loop_xl_mid2x2` | 0 1 2 1 2 3 | 7.08M | 1 | main: how close to XL with 1/3 fewer params? |
| `loop_xl_mid2x2_lr1e-3` | same | 7.08M | 1 | LR check (shared blocks get summed gradients) |
| `unique_d384_l4` | 0 1 2 3 | 7.08M | 2/3 | param-matched control without looping |
| `loop_xl_mid2x3` | 0 1 2 1 2 1 2 3 | 7.08M | 4/3 | does a third pass keep helping? |
| `loop_xl_all1x6` | 0 0 0 0 0 0 | 1.77M | 1 | loop everything (paper: worse than middle-only) |
| `loop_xs_1x2` | 0 0 (d128) | 0.19M | XS | can ONE block, run twice, form an induction circuit? |
| `unique_xs_l1` | 0 (d128) | 0.19M | XS/2 | 1-layer control (no induction expected) |

Comparison points without new runs: the Phase 3 fit L(N) = 0.833 (N/1e6)^-0.234 + 0.969 gives the loss an
unshared model of the same parameter count would be expected to reach. A looped model that lands below that
curve gets more out of each parameter. These are fit values, not measurements, and are labelled as such.

## Analysis

1. Val loss of every run against unique params, drawn on the Phase 3 scaling plot, and against FLOPs.
2. Induction (Phase 4 code, unchanged): heatmap per **pass**. For `loop_xs_1x2`, check whether the same
   head acts as a previous-token head on pass 0 and an induction head on pass 1, and ablate it on one pass only.
3. Optional: one TopK SAE (k=32) on the residual entering pass 4 of `loop_xl_mid2x2` vs XL block 4, same
   settings as Phase 5; compare CE loss recovered and dead latents.

## Cost

XL ran at a median 272k tokens/s on the L4 (~30 min per full pass). Estimated GPU time on the same node:
~30 min each for the three 6-application d384 runs, ~20 min for the 4-layer control, ~40 min for the 8-pass run,
a few minutes each for the XS pair: about 3 GPU-hours in total, plus ~1 hour if the optional SAE is run.
These are estimates from the XL throughput, not measurements.

## Results

TBD.
