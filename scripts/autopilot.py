"""Unattended Phases 2-3 on the GPU node: wave 1 -> pick LRs -> wave 2. Safe to re-run (finished runs are skipped).

    python -u scripts/autopilot.py --parallel 4 [--xxl]

Wave 1: XL baseline (Phase 2, LR 2e-3) + LR sweep {1,2,4,8}e-3 on XS, M, XL at 20% of a pass.
LR choice: lowest final val loss per swept size; S and L (and XXL) take exp of a least-squares line
log(lr) ~ log(N) through the three swept sizes, clipped to the swept range. Recorded in results/lr_choice.json.
Wave 2: main runs for every size (one pass, best LR, checkpoints at fixed fractions) + seed 1 for XS and L.
If the best XL LR is 2e-3, the Phase 2 baseline (same data, batch, budget, LR, seed) is the XL main run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.gpt import GPT, GPTConfig  # noqa: E402

SIZES = {"xs": (128, 2, 4), "s": (160, 4, 5), "m": (192, 6, 6), "l": (256, 6, 8), "xl": (384, 6, 6), "xxl": (512, 8, 8)}
SWEPT = ["xs", "m", "xl"]
LRS = [1e-3, 2e-3, 4e-3, 8e-3]
FRACS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]


def log(msg: str):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(ROOT / "runs" / "autopilot.log", "a") as f:
        f.write(line + "\n")


def queue(configs: list[str], parallel: int, retries: int = 2) -> bool:
    """Run configs; failed runs (no DONE marker) are retried with --resume up to `retries` more times."""
    for attempt in range(retries + 1):
        log(f"queue start ({len(configs)} configs, parallel {parallel}, attempt {attempt + 1})")
        rc = subprocess.call([sys.executable, "-u", "scripts/run_queue.py", "--parallel", str(parallel), *configs], cwd=ROOT)
        log(f"queue end, exit {rc}")
        if rc == 0:
            return True
    return False


def is_done(run_id: str) -> bool:
    return (ROOT / "runs" / run_id / "DONE").exists()


def final_val(run_id: str) -> float:
    rows = list(csv.DictReader(open(ROOT / "runs" / run_id / "metrics.csv")))
    vals = [float(r["val_loss"]) for r in rows if r["val_loss"]]
    return vals[-1] if vals else math.nan


def n_params(size: str) -> int:
    d, L, H = SIZES[size]
    return GPT(GPTConfig(d_model=d, n_layers=L, n_heads=H, ctx_len=256)).num_params()


def lr_tag(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def main_cfg(run_id, size, lr, seed, total):
    d, L, H = SIZES[size]
    return f"""run_id: {run_id}
model: {{d_model: {d}, n_layers: {L}, n_heads: {H}, ctx_len: 256, use_sdpa: true}}
batch_size: 128
grad_accum: 1
total_tokens: {total}
lr: {lr:.4e}
warmup_frac: 0.02
min_lr_frac: 0.1
weight_decay: 0.1
grad_clip: 1.0
eval_every: 250
eval_batches: 20
log_every: 25
ckpt_every: 500
ckpt_fractions: {FRACS}
seed: {seed}
compile: true
data_on_gpu: true
wandb: true
wandb_group: phase-3-main
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--xxl", action="store_true")
    args = ap.parse_args()
    meta = json.loads((ROOT / "data" / "meta.json").read_text())

    # ---------------- wave 1 (longest jobs first to shorten the wall clock)
    sweep = [f"configs/lr_sweep/sweep_{s}_lr{lr_tag(lr)}.yaml" for s in ["xl", "m", "xs"] for lr in LRS]
    queue(["configs/model_xl.yaml", *sweep], args.parallel)
    missing = [f"sweep_{s}_lr{lr_tag(lr)}" for s in SWEPT for lr in LRS if not is_done(f"sweep_{s}_lr{lr_tag(lr)}")]
    if missing:
        log(f"STOP: sweep runs not finished after retries: {missing}. Not choosing LRs from incomplete runs.")
        sys.exit(1)

    # ---------------- LR choice
    best, table = {}, {}
    for s in SWEPT:
        losses = {lr: final_val(f"sweep_{s}_lr{lr_tag(lr)}") for lr in LRS}  # all DONE (checked above)
        table[s] = {lr_tag(k): v for k, v in losses.items()}
        ok = {k: v for k, v in losses.items() if not math.isnan(v)}
        if not ok:
            log(f"STOP: no finished sweep runs for {s}")
            sys.exit(1)
        best[s] = min(ok, key=ok.get)
        edge = " (edge of grid)" if best[s] in (LRS[0], LRS[-1]) else ""
        log(f"best LR {s}: {lr_tag(best[s])}{edge}; final val losses {table[s]}")
    xs = np.log([n_params(s) for s in SWEPT])
    ys = np.log([best[s] for s in SWEPT])
    slope, icept = np.polyfit(xs, ys, 1)
    sizes = ["xs", "s", "m", "l", "xl"] + (["xxl"] if args.xxl else [])
    lr_for = {}
    for s in sizes:
        lr_for[s] = best[s] if s in best else float(np.clip(math.exp(icept + slope * math.log(n_params(s))), LRS[0], LRS[-1]))
    (ROOT / "results" / "lr_choice.json").write_text(json.dumps(
        {"sweep_final_val_loss": table, "best_swept": {s: best[s] for s in SWEPT},
         "fit_log_lr_vs_log_N": {"slope": slope, "intercept": icept},
         "lr_used": lr_for, "non_embedding_params": {s: n_params(s) for s in sizes}}, indent=2))
    log(f"LRs for main runs: { {k: f'{v:.3e}' for k, v in lr_for.items()} }")

    # ---------------- wave 2
    main_dir = ROOT / "configs" / "main"
    main_dir.mkdir(exist_ok=True)
    jobs = []
    order = (["xxl"] if args.xxl else []) + ["xl", "l", "m", "s", "xs"]
    for s in order:
        if s == "xl" and math.isclose(lr_for["xl"], 2e-3) and is_done("xl_baseline"):
            log("XL best LR is 2e-3: xl_baseline doubles as the XL main run")
            continue
        jobs.append((f"main_{s}", s, 0))
    jobs += [("main_l_seed1", "l", 1), ("main_xs_seed1", "xs", 1)]
    paths = []
    for rid, s, seed in jobs:
        p = main_dir / f"{rid}.yaml"
        p.write_text(main_cfg(rid, s, lr_for[s], seed, meta["train_tokens"]))
        paths.append(str(p.relative_to(ROOT)))
    ok = queue(paths, args.parallel)
    log(f"autopilot finished ({'all ok' if ok else 'with failures'})")


if __name__ == "__main__":
    main()
