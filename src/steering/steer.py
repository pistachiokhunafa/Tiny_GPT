"""Phase 6: causal steering with SAE features, random-direction control, fluency, and feature ablation.

    python -m src.steering.steer --config configs/steering.yaml

The config lists the approved features and their PRE-REGISTERED measures (results/steering_plan.md is written
from the same config before any generation). For each feature and each alpha in {0, 2, 4, 8, 16}, we add
alpha * (mean activation when active) * (decoder direction, in raw residual units) to the residual stream
entering the SAE's layer at every position, generate stories from fixed prompts and seeds, and score them.
The control adds a random direction of the same norm with the same alphas.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.sae.train_sae import holdout_region, load_lm, load_sae
from src.tokenizer.bpe import BPETokenizer
from src.utils import ROOT, get_amp_settings

PROMPTS = ["Once upon a time", "One day,", "There was a little", "In a small town,", "Tom and his mom",
           "The sun was shining", "A little bird", "Lily wanted to", "It was a rainy day", "Max had a big"]


@dataclasses.dataclass
class FeatureSpec:
    latent: int
    label: str
    measure: str                 # "wordlist" | "name"
    words: list                  # wordlist: any of these words; name: the name(s)


@dataclasses.dataclass
class SteerConfig:
    sae_run: str = "sae_main"
    sae: str = "topk_k32"
    features: list = dataclasses.field(default_factory=list)
    alphas: list = dataclasses.field(default_factory=lambda: [0, 2, 4, 8, 16])
    seeds_per_prompt: int = 10
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: int = 50
    mean_act_tokens: int = 2_000_000
    ablation_contexts: int = 200


def measure(texts: list[str], spec: FeatureSpec) -> float:
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in spec.words) + r")\b",
                     flags=0 if spec.measure == "name" else re.IGNORECASE)
    return float(np.mean([bool(pat.search(t)) for t in texts]))


def steering_vector(sae, latent: int, scale: float, mean_act: float, alpha: float) -> torch.Tensor:
    """alpha * mean activation * decoder row, converted from scaled SAE units to raw residual units."""
    return alpha * mean_act * sae.W_dec[latent].detach().float() / scale


def random_direction(like: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(like.shape, generator=g).to(like.device)
    return r / r.norm() * like.norm()


@torch.no_grad()
def generate_batch(lm, tok, prompt: str, n: int, max_new: int, temperature: float, top_k: int, seed: int,
                   layer: int | None = None, vec: torch.Tensor | None = None) -> tuple[list[str], list[list[int]]]:
    """n samples from one prompt in one batch; rows stop at <|endoftext|>. Steering adds `vec` at `layer`."""
    device = next(lm.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    start = [tok.eot_id] + tok.encode_ordinary(prompt)
    idx = torch.tensor([start] * n, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    with lm.hooked() as h:
        if vec is not None:
            h.resid_fns[layer] = lambda r: r + vec.to(r.dtype)
        for _ in range(max_new):
            logits, _ = lm(idx[:, -lm.cfg.ctx_len:])
            logits = logits[:, -1].float() / temperature
            kth = logits.topk(top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=g).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, tok.eot_id), nxt)
            idx = torch.cat([idx, nxt[:, None]], 1)
            done |= nxt == tok.eot_id
            if done.all():
                break
    outs, ids = [], []
    for row in idx[:, 1:].tolist():
        cut = row.index(tok.eot_id) if tok.eot_id in row else len(row)
        ids.append(row[:cut])
        outs.append(tok.decode(row[:cut]))
    return outs, ids


@torch.no_grad()
def perplexity(lm, tok, ids_list: list[list[int]], n_prompt: list[int]) -> float:
    """Unsteered model's perplexity on the generated continuations (prompt tokens excluded)."""
    device = next(lm.parameters()).device
    tot, cnt = 0.0, 0
    for ids, k in zip(ids_list, n_prompt):
        seq = [tok.eot_id] + ids[: lm.cfg.ctx_len - 1]
        if len(seq) - 1 <= k:
            continue
        x = torch.tensor([seq], device=device)
        logits, _ = lm(x)
        lp = F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="none")[k:]
        tot += lp.sum().item(); cnt += lp.numel()
    return float(np.exp(tot / max(cnt, 1)))


@torch.no_grad()
def mean_activation_when_active(lm, sae, cfg, latents: list[int], n_tokens: int, device) -> dict[int, float]:
    amp = get_amp_settings(device)
    data = np.memmap(ROOT / "data" / "train.bin", dtype=np.uint16, mode="r")
    lo, hi = holdout_region(len(data), cfg["holdout_frac"])
    s = torch.zeros(len(latents), device=device); c = torch.zeros(len(latents), device=device)
    seen = 0
    for b in range(lo, hi - 256 * 64, 256 * 64):
        idx = torch.from_numpy(np.asarray(data[b:b + 256 * 64], dtype=np.int64).reshape(64, 256)).to(device)
        with amp.autocast():
            r = lm.resid_at(idx, cfg["layer"])
        z = sae.encode(r[:, 1:].reshape(-1, r.shape[-1]).float() * cfg["scale"])[:, latents]
        s += z.sum(0); c += (z > 0).sum(0)
        seen += z.shape[0]
        if seen >= n_tokens:
            break
    return {l: float(s[i] / c[i].clamp_min(1)) for i, l in enumerate(latents)}


@torch.no_grad()
def ablation(lm, sae, cfg, latent: int, n_ctx: int, device) -> dict:
    """On held-out contexts where the feature fires, splice the SAE reconstruction with and without the
    feature (z_latent = 0) and compare the next-token probability of the feature's top-10 promoted tokens."""
    amp = get_amp_settings(device)
    layer, scale = cfg["layer"], cfg["scale"]
    data = np.memmap(ROOT / "data" / "train.bin", dtype=np.uint16, mode="r")
    lo, hi = holdout_region(len(data), cfg["holdout_frac"])
    promoted = ((sae.W_dec[latent] / scale) @ lm.tok_emb.weight.float().t()).topk(10).indices
    p_with, p_without, found = [], [], 0
    for b in range(lo, hi - 256 * 64, 256 * 64):
        idx = torch.from_numpy(np.asarray(data[b:b + 256 * 64], dtype=np.int64).reshape(64, 256)).to(device)
        with amp.autocast():
            r = lm.resid_at(idx, layer)
        z = sae.encode(r.reshape(-1, r.shape[-1]).float() * scale).view(64, 256, -1)
        fires = z[:, 1:, latent] > 0
        if not fires.any():
            continue
        probs = {}
        for name, kill in (("with", False), ("without", True)):
            def splice(res, kill=kill):
                zz = sae.encode(res[:, 1:].float() * scale)
                if kill:
                    zz[..., latent] = 0
                out = res.clone()
                out[:, 1:] = (sae.decode(zz) / scale).to(res.dtype)
                return out
            with lm.hooked() as h:
                h.resid_fns[layer] = splice
                with amp.autocast():
                    logits, _ = lm(idx)
            probs[name] = logits[:, 1:].float().softmax(-1)[..., promoted].sum(-1)[fires]
        p_with.append(probs["with"]); p_without.append(probs["without"])
        found += int(fires.sum())
        if found >= n_ctx:
            break
    pw, po = torch.cat(p_with)[:n_ctx], torch.cat(p_without)[:n_ctx]
    return {"latent": latent, "contexts": int(pw.numel()), "p_promoted_with": float(pw.mean()),
            "p_promoted_without": float(po.mean()), "drop": float((pw - po).mean()),
            "frac_contexts_dropped": float((po < pw).float().mean())}


def write_plan(cfg: SteerConfig, path: Path):
    lines = ["# Steering plan (pre-registered before any steered generation)", "",
             f"SAE: `{cfg.sae_run}/{cfg.sae}`. Alphas: {cfg.alphas} x mean activation when active.",
             f"Generation: {len(PROMPTS)} prompts x {cfg.seeds_per_prompt} samples = "
             f"{len(PROMPTS) * cfg.seeds_per_prompt} stories per setting, {cfg.max_new_tokens} new tokens max, "
             f"temperature {cfg.temperature}, top-k {cfg.top_k}; same seeds for every setting.",
             "Control: random direction with the same norm, same alphas.", "",
             "| Latent | Label | Measure | Words |", "| --- | --- | --- | --- |"]
    for f in cfg.features:
        f = FeatureSpec(**f)
        what = "share of stories containing any of these words (case-insensitive)" if f.measure == "wordlist" \
            else "share of stories using this name (case-sensitive)"
        lines.append(f"| {f.latent} | {f.label} | {what} | {', '.join(f.words)} |")
    lines += ["", "Prompts: " + "; ".join(f"`{p}`" for p in PROMPTS)]
    path.write_text("\n".join(lines) + "\n")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/steering.yaml")
    ap.add_argument("--write-plan", action="store_true", help="only write results/steering_plan.md (commit it before generating)")
    args = ap.parse_args()
    cfg = SteerConfig(**yaml.safe_load((ROOT / args.config).read_text()))
    plan = ROOT / "results" / "steering_plan.md"
    if args.write_plan:
        write_plan(cfg, plan)
        print(f"wrote {plan}")
        return
    if not plan.exists():
        raise SystemExit("results/steering_plan.md missing: run with --write-plan first and commit it")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scfg = yaml.safe_load((ROOT / "runs" / cfg.sae_run / "config.yaml").read_text())
    lm = load_lm(ROOT / scfg["lm_ckpt"], device)
    sae, _ = load_sae(ROOT / "checkpoints" / "sae" / cfg.sae_run / f"{cfg.sae}.pt", device)
    tok = BPETokenizer.load(ROOT / "checkpoints" / "tokenizer" / "bpe.json")
    feats = [FeatureSpec(**f) for f in cfg.features]
    means = mean_activation_when_active(lm, sae, scfg, [f.latent for f in feats], cfg.mean_act_tokens, device)
    rows, samples, abl = [], ["# Steering samples (first 2 stories per setting)", ""], []
    for f in feats:
        base = steering_vector(sae, f.latent, scfg["scale"], means[f.latent], 1.0)
        rand = random_direction(base, seed=f.latent)
        for kind, unit in (("feature", base), ("random", rand)):
            for a in cfg.alphas:
                texts, ids, npr = [], [], []
                for pi, p in enumerate(PROMPTS):
                    t, i = generate_batch(lm, tok, p, cfg.seeds_per_prompt, cfg.max_new_tokens, cfg.temperature,
                                          cfg.top_k, seed=1000 + pi, layer=scfg["layer"],
                                          vec=None if a == 0 else a * unit)
                    texts += t; ids += i; npr += [len(tok.encode_ordinary(p))] * len(t)
                rows.append({"latent": f.latent, "label": f.label, "direction": kind, "alpha": a,
                             "measure": measure(texts, f), "perplexity": perplexity(lm, tok, ids, npr),
                             "n_stories": len(texts), "mean_act": means[f.latent],
                             "vector_norm": float((a * unit).norm())})
                samples += [f"## {f.label} (latent {f.latent}), {kind}, alpha {a}", ""] + [f"> {t}\n" for t in texts[:2]]
                print(rows[-1], flush=True)
        abl.append(ablation(lm, sae, scfg, f.latent, cfg.ablation_contexts, device))
    out = ROOT / "results"
    with open(out / "steering.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(out / "steering_ablation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(abl[0])); w.writeheader(); w.writerows(abl)
    (out / "steering_samples.md").write_text("\n".join(samples) + "\n")
    fig, axes = plt.subplots(1, len(feats), figsize=(3.2 * len(feats), 3.2), squeeze=False)
    for ax, f in zip(axes[0], feats):
        for kind, st in (("feature", "o-"), ("random", "s--")):
            pts = [(r["alpha"], r["measure"]) for r in rows if r["latent"] == f.latent and r["direction"] == kind]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], st, label=kind)
        ax.set_title(f"{f.label} ({f.latent})", fontsize=9); ax.set_xlabel("alpha (x mean activation)")
        ax.set_ylabel("share of stories"); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "steering_dose_response.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
