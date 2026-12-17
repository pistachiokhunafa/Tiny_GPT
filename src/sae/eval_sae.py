"""Evaluate SAEs on the held-out TRAIN slice (never the validation split).

    python -m src.sae.eval_sae --run sae_main [--dead-tokens 10000000] [--ce-tokens 2000000]

Metrics per SAE:
  L0   mean active latents per token
  FVU  sum ||x - x_hat||^2 / sum ||x - mean(x)||^2   (scaled activations)
  CE   next-token loss with the residual at `layer` (positions >= 1) replaced by: the SAE reconstruction (sae),
       zeros (zero), or the mean activation (mean); clean = no replacement. Loss counted on targets of positions >= 1.
  CE recovered = (L_ablate - L_sae) / (L_ablate - L_clean), for ablate in {zero, mean}
  dead = latents never active over `dead_tokens` held-out tokens
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.sae.train_sae import holdout_region, load_lm, load_sae
from src.utils import ROOT, get_amp_settings


def ce_recovered(l_clean: float, l_sae: float, l_ablate: float) -> float:
    return (l_ablate - l_sae) / (l_ablate - l_clean)


def holdout_windows(data, region, ctx, batch):
    lo, hi = region
    starts = np.arange(lo, hi - ctx, ctx)
    for i in range(0, len(starts), batch):
        s = starts[i:i + batch]
        yield torch.from_numpy(np.stack([data[j:j + ctx] for j in s]).astype(np.int64))


@torch.no_grad()
def spliced_loss(lm, idx, layer, replace_fn, amp) -> torch.Tensor:
    """Sum of next-token losses over targets of positions >= 1 and the count, with resid[:, 1:] at
    `layer` replaced by replace_fn(resid[:, 1:]) (None = clean)."""
    with lm.hooked() as h:
        if replace_fn is not None:
            def fn(r):
                r = r.clone()
                r[:, 1:] = replace_fn(r[:, 1:].float()).to(r.dtype)
                return r
            h.resid_fns[layer] = fn
        with amp.autocast():
            logits, _ = lm(idx)
    lp = F.cross_entropy(logits[:, 1:-1].float().transpose(1, 2), idx[:, 2:], reduction="sum")
    return lp, idx[:, 2:].numel()


@torch.no_grad()
def evaluate(run_id: str, dead_tokens: int = 10_000_000, ce_tokens: int = 2_000_000, batch: int = 64,
             device: str | None = None) -> list[dict]:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = yaml.safe_load((ROOT / "runs" / run_id / "config.yaml").read_text())
    layer, ctx, scale = cfg["layer"], cfg["ctx_len"], cfg["scale"]
    lm = load_lm(ROOT / cfg["lm_ckpt"], device)
    amp = get_amp_settings(device)
    data = np.memmap(ROOT / "data" / "train.bin", dtype=np.uint16, mode="r")
    region = holdout_region(len(data), cfg["holdout_frac"])
    names = [s["name"] for s in cfg["saes"]]
    saes = {n: load_sae(ROOT / "checkpoints" / "sae" / run_id / f"{n}.pt", device) for n in names}
    n_lat = {n: saes[n][0].cfg.n_latents for n in names}

    # pass 1: L0, FVU, dead latents over >= dead_tokens held-out tokens; also the mean activation
    fired = {n: torch.zeros(n_lat[n], dtype=torch.bool, device=device) for n in names}
    acc = {n: {"l0": 0.0, "err": 0.0} for n in names}
    s1 = None; s2 = 0.0; ntok = 0
    for idx in holdout_windows(data, region, ctx, batch):
        idx = idx.to(device)
        with amp.autocast():
            r = lm.resid_at(idx, layer)
        x = r[:, 1:].reshape(-1, r.shape[-1]).float() * scale
        s1 = x.sum(0) if s1 is None else s1 + x.sum(0)
        s2 += x.pow(2).sum().item()
        for n in names:
            sae = saes[n][0]
            x_hat, z, _ = sae(x)
            fired[n] |= (z > 0).any(0)
            acc[n]["l0"] += (z > 0).sum().item()
            acc[n]["err"] += (x - x_hat).pow(2).sum().item()
        ntok += x.shape[0]
        if ntok >= dead_tokens:
            break
    mean_x = s1 / ntok
    total_var = s2 - ntok * mean_x.pow(2).sum().item()   # sum ||x - mean||^2
    if ntok < dead_tokens:
        print(f"warning: held-out slice has only {ntok:,} tokens (< {dead_tokens:,}) for the dead-latent check")

    # pass 2: CE metrics on the first ce_tokens held-out tokens
    sums = {"clean": 0.0, "zero": 0.0, "mean": 0.0, **{n: 0.0 for n in names}}
    count, seen = 0, 0
    mean_raw = mean_x / scale
    for idx in holdout_windows(data, region, ctx, batch):
        idx = idx.to(device)
        l, c = spliced_loss(lm, idx, layer, None, amp); sums["clean"] += l.item(); count += c
        sums["zero"] += spliced_loss(lm, idx, layer, lambda r: torch.zeros_like(r), amp)[0].item()
        sums["mean"] += spliced_loss(lm, idx, layer, lambda r: mean_raw.expand_as(r), amp)[0].item()
        for n in names:
            sae = saes[n][0]
            sums[n] += spliced_loss(lm, idx, layer, lambda r, s=sae: s(r * scale)[0] / scale, amp)[0].item()
        seen += idx.numel()
        if seen >= ce_tokens:
            break
    L = {k: v / count for k, v in sums.items()}

    rows = []
    for n in names:
        sae, obj = saes[n]
        rows.append({
            "name": n, "kind": sae.cfg.kind, "k": sae.cfg.k if sae.cfg.kind != "l1" else "",
            "l1_coeff": sae.cfg.l1_coeff if sae.cfg.kind == "l1" else "",
            "n_latents": sae.cfg.n_latents, "train_tokens": obj["tokens"],
            "l0": acc[n]["l0"] / ntok, "fvu": acc[n]["err"] / total_var,
            "ce_clean": L["clean"], "ce_sae": L[n], "ce_zero": L["zero"], "ce_mean": L["mean"],
            "ce_recovered_zero": ce_recovered(L["clean"], L[n], L["zero"]),
            "ce_recovered_mean": ce_recovered(L["clean"], L[n], L["mean"]),
            "dead_frac": 1 - fired[n].float().mean().item(), "dead_check_tokens": ntok, "ce_tokens": seen,
        })
    return rows


def plot(rows: list[dict], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, lab in ((axes[0], "ce_recovered_zero", "CE loss recovered (vs zero ablation)"),
                         (axes[1], "ce_recovered_mean", "CE loss recovered (vs mean ablation)")):
        for i, kind in enumerate(sorted({r["kind"] for r in rows})):
            tag = lambda r: (f"λ={float(r['l1_coeff']):.3g}" if r["kind"] == "l1" else f"k={r['k']}")
            pts = sorted((float(r["l0"]), float(r[key]), tag(r)) for r in rows if r["kind"] == kind)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=f"C{i}", label=kind.upper() if kind != "batchtopk" else "BatchTopK")
            for x, y, n in pts:
                ax.annotate(n, (x, y), fontsize=6, textcoords="offset points", xytext=(3, -8))
        ax.set_xscale("log"); ax.set_xlabel("L0 (mean active latents per token)"); ax.set_ylabel(lab)
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("SAEs on XL residual stream (entering block 4), 6,144 latents", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", default=["sae_main", "sae_l1_extra"], help="one or more SAE training runs (same LM and layer)")
    ap.add_argument("--dead-tokens", type=int, default=10_000_000)
    ap.add_argument("--ce-tokens", type=int, default=2_000_000)
    ap.add_argument("--plot-only", action="store_true", help="redraw the plot from results/sae_sweep.csv")
    args = ap.parse_args()
    if args.plot_only:
        plot(list(csv.DictReader(open(ROOT / "results" / "sae_sweep.csv"))), ROOT / "results" / "sae_l0_vs_ce.png")
        return
    rows = [r for run in args.run for r in evaluate(run, args.dead_tokens, args.ce_tokens)]
    out = ROOT / "results"
    with open(out / "sae_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    plot(rows, out / "sae_l0_vs_ce.png")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
