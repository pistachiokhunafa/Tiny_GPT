"""Phase 3 analysis: L(N) = a * N^(-alpha) + c fit with bootstrap, loss-vs-compute with lower envelope.

    python -m src.analysis.scaling
Reads runs/<run_id>/{metrics.csv,config.yaml} for the main runs and writes
results/scaling.csv, results/scaling_fit.json, results/scaling_loss_vs_params.png, results/scaling_loss_vs_compute.png.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import curve_fit

from src.utils import ROOT

SIZE_ORDER = ["xs", "s", "m", "l", "xl", "xxl"]


def power_law(n, a, alpha, c):
    return a * np.power(n, -alpha) + c


def fit_power_law(n, loss, p0=None):
    """Fit L = a N^-alpha + c. Works in units of 1e6 params for conditioning; returns (a, alpha, c) in those units."""
    n = np.asarray(n, dtype=float) / 1e6
    loss = np.asarray(loss, dtype=float)
    p0 = p0 or (loss.max() - loss.min() + 0.1, 0.3, max(loss.min() - 0.1, 0.0))
    popt, _ = curve_fit(power_law, n, loss, p0=p0, bounds=([0, 0, 0], [np.inf, 5, np.inf]), maxfev=20000)
    return popt


def bootstrap_alpha(n, loss, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    n, loss = np.asarray(n, float), np.asarray(loss, float)
    alphas, failed = [], 0
    for _ in range(reps):
        idx = rng.integers(0, len(n), len(n))
        if len(np.unique(n[idx])) < 3:
            failed += 1
            continue
        try:
            alphas.append(fit_power_law(n[idx], loss[idx])[1])
        except Exception:
            failed += 1
    return np.array(alphas), failed


def read_run(run_id: str) -> dict | None:
    d = ROOT / "runs" / run_id
    if not (d / "metrics.csv").exists() or not (d / "config.yaml").exists():
        return None
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    rows = list(csv.DictReader(open(d / "metrics.csv")))
    evals = [(int(r["tokens"]), float(r["val_loss"])) for r in rows if r["val_loss"]]
    return {"run_id": run_id, "cfg": cfg, "evals": evals, "done": (d / "DONE").exists()}


def main_run_ids() -> list[str]:
    ids = sorted(p.stem for p in (ROOT / "configs" / "main").glob("*.yaml"))
    if "main_xl" not in ids:          # XL main run reused from the Phase 2 baseline (same settings)
        ids.append("xl_baseline")
    return ids


def size_of(run: dict) -> str:
    m = run["cfg"]["model"]
    for s, (d, L) in {"xs": (128, 2), "s": (160, 4), "m": (192, 6), "l": (256, 6), "xl": (384, 6), "xxl": (512, 8)}.items():
        if m["d_model"] == d and m["n_layers"] == L:
            return s
    raise ValueError(m)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [r for r in (read_run(i) for i in main_run_ids()) if r is not None and r["done"]]
    if len(runs) < 3:
        raise SystemExit(f"only {len(runs)} finished main runs; need >= 3")
    table = []
    for r in runs:
        meta = r["cfg"]["meta"]
        table.append({"run_id": r["run_id"], "size": size_of(r), "seed": r["cfg"]["train"]["seed"],
                      "non_embedding_params": meta["non_embedding_params"], "lr": r["cfg"]["train"]["lr"],
                      "tokens": r["evals"][-1][0], "final_val_loss": r["evals"][-1][1]})
    table.sort(key=lambda t: (SIZE_ORDER.index(t["size"]), t["seed"]))
    out = ROOT / "results"
    with open(out / "scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    # fit on seed-0 runs (one point per size); seed-1 runs measure noise
    pts = [t for t in table if t["seed"] == 0]
    N = np.array([t["non_embedding_params"] for t in pts], float)
    Lf = np.array([t["final_val_loss"] for t in pts], float)
    a, alpha, c = fit_power_law(N, Lf)
    boots, failed = bootstrap_alpha(N, Lf)

    # success checks from the project plan
    monotone = all(x > y for x, y in zip(Lf, Lf[1:]))
    by_size = {}
    for t in table:
        by_size.setdefault(t["size"], []).append(t["final_val_loss"])
    seed_spread = {s: max(v) - min(v) for s, v in by_size.items() if len(v) > 1}
    gaps = {f"{pts[i]['size']}->{pts[i + 1]['size']}": pts[i]["final_val_loss"] - pts[i + 1]["final_val_loss"]
            for i in range(len(pts) - 1)}

    fit = {"form": "L(N) = a * (N/1e6)^(-alpha) + c, N = non-embedding params",
           "a": a, "alpha": alpha, "c": c,
           "alpha_bootstrap_95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if len(boots) else None,
           "bootstrap_reps_ok": int(len(boots)), "bootstrap_reps_failed": int(failed),
           "bootstrap_method": "resample (N, L) points with replacement, refit; reps with < 3 distinct sizes skipped",
           "loss_decreases_with_size": monotone, "seed_spread": seed_spread, "neighbour_gaps": gaps,
           "points": [{"size": t["size"], "N": t["non_embedding_params"], "val_loss": t["final_val_loss"]} for t in pts]}
    (out / "scaling_fit.json").write_text(json.dumps(fit, indent=2))

    # plot 1: loss vs params
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter([t["non_embedding_params"] for t in table], [t["final_val_loss"] for t in table],
               c=["C0" if t["seed"] == 0 else "C1" for t in table], zorder=3)
    for t in pts:
        ax.annotate(t["size"].upper(), (t["non_embedding_params"], t["final_val_loss"]), textcoords="offset points", xytext=(5, 5))
    xs = np.logspace(math.log10(N.min() * 0.7), math.log10(N.max() * 1.4), 100)
    ax.plot(xs, power_law(xs / 1e6, a, alpha, c), "k--",
            label=f"fit: α = {alpha:.3f}" + (f" [{fit['alpha_bootstrap_95'][0]:.3f}, {fit['alpha_bootstrap_95'][1]:.3f}]" if fit["alpha_bootstrap_95"] else "") + f", c = {c:.3f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("non-embedding parameters N"); ax.set_ylabel("validation loss (nats/token)")
    ax.set_title("TinyStories: loss vs model size (one pass, 486M tokens)")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "scaling_loss_vs_params.png", dpi=150); plt.close(fig)

    # plot 2: loss vs compute C = 6 N D, with the lower envelope over all runs
    fig, ax = plt.subplots(figsize=(6, 4.5))
    allpts = []
    for r in runs:
        n = r["cfg"]["meta"]["non_embedding_params"]
        C = np.array([6 * n * tok for tok, _ in r["evals"]], float)
        L = np.array([v for _, v in r["evals"]], float)
        if r["cfg"]["train"]["seed"] != 0:
            continue
        ax.plot(C, L, label=f"{size_of(r).upper()} ({n / 1e6:.1f}M)", alpha=0.8)
        allpts += list(zip(C, L))
    allpts.sort()
    env_c, env_l, best = [], [], np.inf
    for cval, lval in allpts:
        if lval < best:
            best = lval
            env_c.append(cval); env_l.append(lval)
    ax.plot(env_c, env_l, "k-", lw=2, alpha=0.6, label="lower envelope")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training compute C = 6·N·tokens (FLOPs)"); ax.set_ylabel("validation loss (nats/token)")
    ax.set_title("Loss vs compute"); ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "scaling_loss_vs_compute.png", dpi=150); plt.close(fig)
    print(json.dumps(fit, indent=2))


if __name__ == "__main__":
    main()
