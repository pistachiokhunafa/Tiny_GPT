"""Phase 4: induction heads. Scores, ablations and the phase change over training.

    python -m src.analysis.induction --run main_xl --tag xl
Measures on repeated random tokens: [EOT, t_1..t_50, t_1..t_50]. Position p (1-based token index) in the
second half holds the same token as p - 50, so an induction head at p attends to p - 49 (the token that came
after the earlier copy). Prev-token heads attend to p - 1.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.utils import ROOT

HALF = 50


def repeated_tokens(batch: int, vocab: int, eot: int, seed: int, device) -> torch.Tensor:
    """(batch, 1 + 2*HALF): EOT then HALF random non-special tokens repeated once."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randint(0, eot, (batch, HALF), generator=g)   # eot is the last id; exclude it
    return torch.cat([torch.full((batch, 1), eot), r, r], dim=1).to(device)


@torch.no_grad()
def per_position_loss(model, idx: torch.Tensor) -> torch.Tensor:
    """Mean over batch of next-token loss at each position 0..T-2: (T-1,)."""
    logits, _ = model(idx)
    lp = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), idx[:, 1:], reduction="none")
    return lp.mean(0)


def half_losses(pos_loss: torch.Tensor) -> tuple[float, float]:
    """First half: predicting tokens 2..50 (positions 1..49). Second half: predicting tokens 52..100
    (positions 51..99), each of which is a repeat that induction can copy."""
    return pos_loss[1:HALF].mean().item(), pos_loss[HALF + 1:2 * HALF].mean().item()


@torch.no_grad()
def head_scores(model, idx: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Induction and previous-token scores, each (n_layers, n_heads)."""
    with model.hooked(store=True) as h:
        model(idx)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    T = idx.shape[1]
    ind = np.zeros((L, H))
    prev = np.zeros((L, H))
    q2 = torch.arange(HALF + 1, T, device=idx.device)       # second-half positions 51..100
    qa = torch.arange(1, T, device=idx.device)
    for l in range(L):
        att = h.cache[f"pattern.{l}"]                       # (B, H, T, T)
        ind[l] = att[:, :, q2, q2 - (HALF - 1)].mean(dim=(0, 2)).cpu().numpy()
        prev[l] = att[:, :, qa, qa - 1].mean(dim=(0, 2)).cpu().numpy()
    return ind, prev


@torch.no_grad()
def mean_z(model, idx: torch.Tensor) -> dict[int, torch.Tensor]:
    """Per-layer mean of per-head attention outputs z over the batch: {layer: (T, H, head_dim)}."""
    with model.hooked(store=True) as h:
        model(idx)
    return {l: h.cache[f"z.{l}"].mean(0) for l in range(model.cfg.n_layers)}


@torch.no_grad()
def loss_with_ablation(model, idx, heads: list[tuple[int, int]], means: dict | None, positions="second"):
    """Mean-ablate (or zero if means is None) the given heads; return (first-half, second-half) loss
    for repeated tokens, or overall loss if positions == 'all'."""
    with model.hooked() as h:
        for l, hd in heads:
            rep = None if means is None else means[l][: idx.shape[1], hd]   # (T, head_dim), broadcasts over batch
            h.head_edits.setdefault(l, {})[hd] = rep
        pl = per_position_loss(model, idx)
    if positions == "all":
        return pl.mean().item()
    return half_losses(pl)


def text_batch(val_bin: Path, batch: int, T: int, seed: int, device) -> torch.Tensor:
    data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(data) - T, batch)
    return torch.from_numpy(np.stack([data[i:i + T] for i in ix]).astype(np.int64)).to(device)


def analyse(model, eot: int, device, n_top: int = 3, n_random_draws: int = 5, batch: int = 64, seed: int = 0) -> dict:
    vocab = model.cfg.vocab_size
    idx = repeated_tokens(batch, vocab, eot, seed, device)
    ref = repeated_tokens(batch, vocab, eot, seed + 1, device)        # separate batch for mean activations
    first, second = half_losses(per_position_loss(model, idx))
    ind, prev = head_scores(model, idx)
    L, H = ind.shape
    order = np.dstack(np.unravel_index(np.argsort(-ind, axis=None), ind.shape))[0]
    top = [tuple(map(int, x)) for x in order[:n_top]]
    pairs = {}
    for l, hd in top:
        if l == 0:
            pairs[f"{l}.{hd}"] = None
        else:
            pl, ph = np.unravel_index(np.argmax(prev[:l]), prev[:l].shape)
            pairs[f"{l}.{hd}"] = {"prev_head": f"{int(pl)}.{int(ph)}", "prev_score": float(prev[pl, ph])}

    means_rep = mean_z(model, ref)
    T_text = model.cfg.ctx_len
    text = text_batch(ROOT / "data" / "val.bin", batch, T_text, seed, device)
    text_ref = text_batch(ROOT / "data" / "val.bin", batch, T_text, seed + 1, device)
    means_text = mean_z(model, text_ref)
    text_clean = loss_with_ablation(model, text, [], None, "all")

    rows = [{"ablation": "none", "heads": "", "first_half_loss": first, "second_half_loss": second,
             "text_loss": text_clean}]

    def add(name, heads):
        f, s = loss_with_ablation(model, idx, heads, means_rep)
        t = loss_with_ablation(model, text, heads, means_text, "all")
        rows.append({"ablation": name, "heads": " ".join(f"{l}.{h}" for l, h in heads),
                     "first_half_loss": f, "second_half_loss": s, "text_loss": t})

    for l, hd in top:
        add(f"induction head {l}.{hd}", [(l, hd)])
    add(f"top {len(top)} induction heads", top)
    rng = np.random.default_rng(seed)
    others = [(l, hd) for l in range(L) for hd in range(H) if (l, hd) not in top]
    for d in range(n_random_draws):
        pick = [others[i] for i in rng.choice(len(others), size=min(len(top), len(others)), replace=False)]
        add(f"random heads draw {d}", pick)
    rand = [r for r in rows if r["ablation"].startswith("random")]
    summary = {
        "first_half_loss": first, "second_half_loss": second, "text_loss": text_clean,
        "induction_scores": ind.round(4).tolist(), "prev_token_scores": prev.round(4).tolist(),
        "top_induction_heads": [{"head": f"{l}.{hd}", "score": float(ind[l, hd])} for l, hd in top],
        "prev_token_pairs": pairs,
        "second_half_loss_ablate_top": rows[1 + len(top)]["second_half_loss"],
        "second_half_loss_ablate_random_mean": float(np.mean([r["second_half_loss"] for r in rand])) if rand else None,
        "text_loss_ablate_top": rows[1 + len(top)]["text_loss"],
        "text_loss_ablate_random_mean": float(np.mean([r["text_loss"] for r in rand])) if rand else None,
        "ablation": "mean over a separate batch of the same kind, per position, applied to z before W_o",
        "batch": batch, "seed": seed,
    }
    return {"summary": summary, "rows": rows}


@torch.no_grad()
def variants(model, eot: int, device, batch: int = 64, seed: int = 0) -> dict:
    """Extra diagnostics (not the headline metric): the same repeat test with tokens drawn (a) uniformly
    (the CLAUDE.md protocol), (b) from the training unigram distribution, (c) as real 50-token chunks from
    the held-out train slice (last 2.5% of train.bin)."""
    data = np.memmap(ROOT / "data" / "train.bin", dtype=np.uint16, mode="r")
    counts = np.bincount(np.asarray(data[:20_000_000]), minlength=model.cfg.vocab_size).astype(float)
    counts[eot] = 0
    rng = np.random.default_rng(seed)
    lo = int(len(data) * 0.975)

    def rep(r):
        r = torch.as_tensor(np.asarray(r, dtype=np.int64))
        return torch.cat([torch.full((batch, 1), eot), r, r], 1).to(device)

    real = np.stack([data[i:i + HALF] for i in rng.integers(lo, len(data) - HALF, batch)])
    out = {}
    for name, idx in (("uniform_random", repeated_tokens(batch, model.cfg.vocab_size, eot, seed, device)),
                      ("unigram_random", rep(rng.choice(model.cfg.vocab_size, (batch, HALF), p=counts / counts.sum()))),
                      ("real_text_chunk", rep(real))):
        f, s = half_losses(per_position_loss(model, idx))
        ind, _ = head_scores(model, idx)
        top = np.argsort(-ind, axis=None)[:3]
        out[name] = {"first_half_loss": f, "second_half_loss": s, "max_induction_score": float(ind.max()),
                     "top_heads": [f"{t // ind.shape[1]}.{t % ind.shape[1]}" for t in top]}
    return out


def phase_change(run_id: str, eot: int, device, batch: int = 64) -> list[dict]:
    from src.train import load_model_from_ckpt
    ck = sorted((ROOT / "checkpoints" / run_id).glob("ckpt_step*.pt"))
    metrics = list(csv.DictReader(open(ROOT / "runs" / run_id / "metrics.csv")))
    out = []
    for p in ck:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        step = obj["step"]
        model = load_model_from_ckpt(p, device)
        idx = repeated_tokens(batch, model.cfg.vocab_size, eot, 0, device)
        ind, prev = head_scores(model, idx)
        f, s = half_losses(per_position_loss(model, idx))
        near = min(metrics, key=lambda r: abs(int(r["step"]) - step))
        out.append({"step": step, "tokens": obj.get("tokens_seen", int(near["tokens"])),
                    "max_induction_score": float(ind.max()), "max_prev_token_score": float(prev.max()),
                    "train_loss": float(near["train_loss"]), "rep_first_half_loss": f, "rep_second_half_loss": s})
    return out


def plot_heatmaps(summary: dict, title: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ind, prev = np.array(summary["induction_scores"]), np.array(summary["prev_token_scores"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, m, name in zip(axes, (ind, prev), ("induction score (attn to p-49)", "previous-token score (attn to p-1)")):
        im = ax.imshow(m, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xlabel("head"); ax.set_ylabel("layer"); ax.set_title(name, fontsize=9)
        ax.set_xticks(range(m.shape[1])); ax.set_yticks(range(m.shape[0]))
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if v < 0.6 else "k")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_phase_change(series: dict[str, list[dict]], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax2 = ax1.twinx()
    for i, (name, rows) in enumerate(series.items()):
        if not rows:
            continue
        t = [r["tokens"] for r in rows]
        ax1.plot(t, [r["max_induction_score"] for r in rows], "o-", color=f"C{i}", label=f"{name}: max induction score")
        ax2.plot(t, [r["train_loss"] for r in rows], "s--", color=f"C{i}", alpha=0.5, label=f"{name}: train loss")
    ax1.set_xscale("log")
    ax1.set_xlabel("tokens seen"); ax1.set_ylabel("max induction score"); ax2.set_ylabel("train loss (nats/token)")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")
    ax1.set_title("Induction heads form during training")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    from src.train import load_model_from_ckpt
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="tag=run_id, e.g. xl=main_xl xs=main_xs l=main_l")
    ap.add_argument("--main", default="xl", help="tag whose results get the headline file names")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eot = json.loads((ROOT / "data" / "meta.json").read_text())["eot_id"]
    out = ROOT / "results"
    results, series = {}, {}
    for spec in args.runs:
        tag, run_id = spec.split("=")
        model = load_model_from_ckpt(ROOT / "checkpoints" / run_id / "ckpt_latest.pt", device)
        res = analyse(model, eot, device)
        series[tag] = phase_change(run_id, eot, device)
        results[tag] = {"run_id": run_id, **res["summary"], "phase_change": series[tag],
                        "variants_diagnostic": variants(model, eot, device)}
        suffix = "" if tag == args.main else f"_{tag}"
        plot_heatmaps(res["summary"], f"{tag.upper()} ({run_id}): attention scores on repeated random tokens",
                      out / f"induction_heatmap{suffix}.png")
        with open(out / f"induction_ablation{suffix}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res["rows"][0]))
            w.writeheader(); w.writerows(res["rows"])
        s = res["summary"]
        print(f"{tag}: rep loss first {s['first_half_loss']:.3f} second {s['second_half_loss']:.3f}; "
              f"top heads {s['top_induction_heads']}; ablate top -> {s['second_half_loss_ablate_top']:.3f}, "
              f"random -> {s['second_half_loss_ablate_random_mean']:.3f}", flush=True)
    plot_phase_change(series, out / "induction_phase_change.png")
    (out / "induction.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
