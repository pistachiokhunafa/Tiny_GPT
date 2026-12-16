"""Phase 2 outputs for the XL baseline: results/xl_baseline.json, results/xl_loss_curve.png, results/samples_xl.md.

    python -m src.analysis.phase2_report [--run xl_baseline] [--solo-from-step 4000]

Throughput: the run shared the GPU with the LR sweep for its first ~3,500 steps, so tokens/sec is reported as
the median over logged intervals from --solo-from-step on (when it ran alone), skipping intervals that
contain an eval + sampling pass. The full series stays in runs/<run>/metrics.csv.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
import torch
import yaml

from src.utils import ROOT


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="xl_baseline")
    ap.add_argument("--solo-from-step", type=int, default=4000)
    ap.add_argument("--n-samples", type=int, default=10)
    args = ap.parse_args()
    run_dir = ROOT / "runs" / args.run
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    rows = list(csv.DictReader(open(run_dir / "metrics.csv")))
    evals = [(int(r["step"]), int(r["tokens"]), float(r["val_loss"])) for r in rows if r["val_loss"]]
    train = [(int(r["step"]), int(r["tokens"]), float(r["train_loss"])) for r in rows]
    eval_steps = {s for s, _, _ in evals}
    every = cfg["train"]["log_every"]
    solo = [int(r["tokens_per_sec"]) for r in rows
            if r["tokens_per_sec"] and int(r["step"]) >= args.solo_from_step
            and (int(r["step"]) - every) not in eval_steps and int(r["step"]) not in eval_steps]
    increases = [(a[0], b[0], round(b[2] - a[2], 5)) for a, b in zip(evals, evals[1:]) if b[2] > a[2]]
    peak = max(float(r["gpu_mem_gb"]) for r in rows if r["gpu_mem_gb"])

    out = ROOT / "results"
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot([t for _, t, _ in train], [l for _, _, l in train], lw=0.8, alpha=0.6, label="train (per logged step)")
    ax.plot([t for _, t, _ in evals], [l for _, _, l in evals], "o-", ms=2.5, label="validation (20 fixed batches)")
    ax.set_xscale("log"); ax.set_xlabel("tokens seen"); ax.set_ylabel("loss (nats/token)")
    ax.set_ylim(min(l for _, _, l in evals) - 0.1, 4.5)
    ax.set_title(f"XL ({cfg['meta']['non_embedding_params'] / 1e6:.1f}M non-embedding params), one pass over TinyStories")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "xl_loss_curve.png", dpi=150); plt.close(fig)

    # 10 sample stories from the final checkpoint (fixed prompts and seed)
    from src.sample import sample_stories
    from src.tokenizer.bpe import BPETokenizer
    from src.train import load_model_from_ckpt
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model_from_ckpt(ROOT / "checkpoints" / args.run / "ckpt_latest.pt", device)
    tok = BPETokenizer.load(ROOT / "checkpoints" / "tokenizer" / "bpe.json")
    prompts = ["Once upon a time", "One day,", "Lily and Tom", "There was a little dog named", "The sun was shining",
               "Mom said,", "In a small town,", "Ben had a red ball.", "The little bird", "It was a rainy day"]
    stories = sample_stories(model, tok, prompts[:args.n_samples], max_new_tokens=230, seed=0, temperature=0.8, top_k=50)
    lines = [f"# {args.n_samples} sample stories from the final XL baseline checkpoint", "",
             "Temperature 0.8, top-k 50, seed 0, up to 230 new tokens or <|endoftext|>. Prompt in bold.", ""]
    for p, s in zip(prompts, stories):
        lines += [f"## {p}", "", f"**{p}**{s[len(p):] if s.startswith(p) else ' ' + s}", ""]
    (out / "samples_xl.md").write_text("\n".join(lines))

    summary = {
        "run": args.run, "git_hash": cfg["meta"]["git_hash"], "gpu": cfg["meta"]["gpu"],
        "non_embedding_params": cfg["meta"]["non_embedding_params"], "total_params": cfg["meta"]["total_params"],
        "steps": train[-1][0], "tokens": train[-1][1], "tokens_per_step": cfg["meta"]["tokens_per_step"],
        "lr": cfg["train"]["lr"], "amp_dtype": cfg["meta"]["amp_dtype"],
        "final_val_loss": evals[-1][2], "final_train_loss_logged": train[-1][2], "n_evals": len(evals),
        "val_loss_increases_between_evals": increases,
        "tokens_per_sec_solo_median": float(np.median(solo)) if solo else None,
        "tokens_per_sec_solo_intervals": len(solo),
        "tokens_per_sec_note": f"median over logged intervals from step {args.solo_from_step} on, when the run had the GPU "
                               "to itself; intervals containing eval/sampling excluded. Earlier steps shared the GPU.",
        "peak_gpu_memory_gb": peak,
        "peak_memory_note": "torch.cuda.max_memory_allocated; the process also holds ~1 GB CUDA context and the on-GPU token data",
        "resumed_from_step": 500,
    }
    (out / "xl_baseline.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
