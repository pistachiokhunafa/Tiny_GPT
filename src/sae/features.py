"""Feature study for one SAE: top-activating contexts, activation histograms, logit effects.

    python -m src.sae.features --run sae_main --sae topk_k32 [--tokens 5000000]

Contexts come from the held-out TRAIN slice (never validation). For every latent we keep the 20 highest
activations, at most one per 256-token window so one story cannot fill the list. Selection: 40 random live
latents (seeded) + the 10 most frequently active. Writes results/features/<sae>/feature_<id>.md, index.md
(the labelling sheet), histograms.png and features.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.sae.train_sae import holdout_region, load_lm, load_sae
from src.tokenizer.bpe import BPETokenizer
from src.utils import ROOT, get_amp_settings

TOP = 20
BINS = torch.logspace(-2, 2, 41)   # histogram bin edges for (scaled) activation values


@torch.no_grad()
def collect(run_id: str, sae_name: str, n_tokens: int, batch: int = 64, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = yaml.safe_load((ROOT / "runs" / run_id / "config.yaml").read_text())
    layer, ctx, scale = cfg["layer"], cfg["ctx_len"], cfg["scale"]
    lm = load_lm(ROOT / cfg["lm_ckpt"], device)
    sae, _ = load_sae(ROOT / "checkpoints" / "sae" / run_id / f"{sae_name}.pt", device)
    amp = get_amp_settings(device)
    data = np.memmap(ROOT / "data" / "train.bin", dtype=np.uint16, mode="r")
    lo, hi = holdout_region(len(data), cfg["holdout_frac"])
    n = sae.cfg.n_latents
    top_val = torch.zeros(TOP, n, device=device)
    top_win = torch.full((TOP, n), -1, dtype=torch.long, device=device)
    top_pos = torch.zeros(TOP, n, dtype=torch.long, device=device)
    freq = torch.zeros(n, device=device)
    hist = torch.zeros(n, len(BINS) + 1, device=device)
    bins = BINS.to(device)
    starts = np.arange(lo, hi - ctx, ctx)
    seen = 0
    for b in range(0, len(starts), batch):
        s = starts[b:b + batch]
        idx = torch.from_numpy(np.stack([data[j:j + ctx] for j in s]).astype(np.int64)).to(device)
        with amp.autocast():
            r = lm.resid_at(idx, layer)
        x = r[:, 1:].float() * scale                       # (B, T-1, d), position 0 excluded
        z = sae.encode(x.reshape(-1, x.shape[-1])).view(x.shape[0], x.shape[1], n)
        active = z > 0
        freq += active.sum((0, 1))
        vals = z[active]
        lat = active.nonzero()[:, 2]
        hist.index_put_((lat, torch.bucketize(vals, bins)), torch.ones_like(vals), accumulate=True)
        m, pos = z.max(1)                                  # best position per window: (B, n)
        win = torch.as_tensor(s, device=device)[:, None].expand_as(m)
        cv = torch.cat([top_val, m]); cw = torch.cat([top_win, win]); cp = torch.cat([top_pos, pos + 1])
        v, i = cv.topk(TOP, dim=0)
        top_val, top_win, top_pos = v, cw.gather(0, i), cp.gather(0, i)
        seen += x.shape[0] * x.shape[1]
        if seen >= n_tokens:
            break
    W_U = lm.tok_emb.weight.float()                        # tied unembedding (vocab, d)
    logit_fx = (sae.W_dec.float() / scale) @ W_U.t()        # direct effect of each decoder direction: (n, vocab)
    return {"freq": (freq / seen).cpu(), "top_val": top_val.cpu(), "top_win": top_win.cpu(),
            "top_pos": top_pos.cpu(), "hist": hist.cpu(), "logit_fx": logit_fx.cpu(), "tokens": seen,
            "ctx": ctx, "data": data, "cfg": cfg}


def ctx_text(tok: BPETokenizer, data, win: int, pos: int, left: int = 24, right: int = 6) -> str:
    ids = data[win: win + 256].astype(np.int64)
    a, b = max(0, pos - left), min(len(ids), pos + right + 1)
    piece = lambda js: tok.decode([int(i) for i in js if i != tok.eot_id]).replace("\n", "⏎")
    eot = lambda js: "¶" if any(i == tok.eot_id for i in js) else ""
    before, here, after = ids[a:pos], ids[pos:pos + 1], ids[pos + 1:b]
    return f"{eot(before)}{piece(before)}**[{piece(here)}]**{piece(after)}"


def select(freq: torch.Tensor, seed: int = 0, n_random: int = 40, n_frequent: int = 10) -> list[tuple[int, str]]:
    live = (freq > 0).nonzero().flatten().numpy()
    frequent = [int(i) for i in torch.argsort(freq, descending=True)[:n_frequent]]
    rng = np.random.default_rng(seed)
    pool = np.array([i for i in live if i not in frequent])
    rand = [int(i) for i in rng.choice(pool, size=min(n_random, len(pool)), replace=False)]
    return [(i, "random") for i in sorted(rand)] + [(i, "frequent") for i in frequent]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="sae_main")
    ap.add_argument("--sae", default="topk_k32")
    ap.add_argument("--tokens", type=int, default=5_000_000)
    args = ap.parse_args()
    res = collect(args.run, args.sae, args.tokens)
    tok = BPETokenizer.load(ROOT / "checkpoints" / "tokenizer" / "bpe.json")
    out = ROOT / "results" / "features" / args.sae
    out.mkdir(parents=True, exist_ok=True)
    chosen = select(res["freq"])
    summary = {"run": args.run, "sae": args.sae, "tokens_scanned": res["tokens"], "source": "held-out train slice",
               "live_latents": int((res["freq"] > 0).sum()), "n_latents": len(res["freq"]), "features": []}
    index = ["# Feature labelling sheet: " + args.sae, "",
             f"Scanned {res['tokens']:,} held-out train tokens. Proposed labels are Claude's proposals; "
             "fill in the Label and Verdict columns (single / mixed / unclear).", "",
             "| Latent | Group | Freq (% tokens) | Proposed label (Claude) | Label (Vishal) | Verdict |",
             "| --- | --- | --- | --- | --- | --- |"]
    for lat, group in chosen:
        f = float(res["freq"][lat])
        lf = res["logit_fx"][lat]
        up = [tok.token_str(int(i)) for i in lf.topk(10).indices]
        down = [tok.token_str(int(i)) for i in (-lf).topk(10).indices]
        ctxs = []
        for j in range(TOP):
            w, p, v = int(res["top_win"][j, lat]), int(res["top_pos"][j, lat]), float(res["top_val"][j, lat])
            if w < 0 or v <= 0:
                continue
            ctxs.append((v, ctx_text(tok, res["data"], w, p)))
        lines = [f"# Latent {lat} ({group})", "",
                 f"- Active on {100 * f:.4f}% of tokens", f"- Max activation seen: {ctxs[0][0]:.3f}" if ctxs else "- never active",
                 f"- Promotes (direct logit effect): {', '.join(repr(t) for t in up)}",
                 f"- Suppresses: {', '.join(repr(t) for t in down)}", "",
                 "**Proposed label (Claude):** TBD", "", "**Label (Vishal):** ", "",
                 "## Top activating contexts (firing token in **[ ]**, ¶ = story boundary, ⏎ = newline)", ""]
        lines += [f"{i + 1}. `{v:.2f}` {t}" for i, (v, t) in enumerate(ctxs)]
        (out / f"feature_{lat}.md").write_text("\n".join(lines) + "\n")
        index.append(f"| [{lat}](feature_{lat}.md) | {group} | {100 * f:.4f} | TBD |  |  |")
        summary["features"].append({"latent": lat, "group": group, "freq": f, "promotes": up, "suppresses": down,
                                    "top_contexts": ctxs[:5]})
    (out / "index.md").write_text("\n".join(index) + "\n")
    (out / "features.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # histograms for the selected latents, one small panel each
    cols = 10
    rows_n = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 1.6, rows_n * 1.3), sharex=True)
    for ax, (lat, group) in zip(axes.flat, chosen):
        h = res["hist"][lat, 1:-1].numpy()
        ax.bar(range(len(h)), h, width=1.0, color="C0" if group == "random" else "C1")
        ax.set_title(str(lat), fontsize=7); ax.set_yticks([]); ax.set_xticks([])
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis("off")
    fig.suptitle(f"{args.sae}: activation histograms (log bins 0.01-100; blue random, orange frequent)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "histograms.png", dpi=110); plt.close(fig)
    print(f"wrote {len(chosen)} feature reports to {out}")


if __name__ == "__main__":
    main()
