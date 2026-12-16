"""Text generation from a trained checkpoint."""
from __future__ import annotations

import argparse

import torch

from src.tokenizer.bpe import BPETokenizer


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int | None = 50,
             generator: torch.Generator | None = None, stop_id: int | None = None) -> torch.Tensor:
    """Autoregressive sampling (full recompute each step; the models here are small)."""
    model.eval()
    ctx = model.cfg.ctx_len
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -ctx:])
        logits = logits[:, -1, :].float()
        if temperature == 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = logits.softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=generator)
        idx = torch.cat([idx, nxt], dim=1)
        if stop_id is not None and bool((nxt == stop_id).all()):
            break
    return idx


def sample_stories(model, tok: BPETokenizer, prompts: list[str], max_new_tokens: int = 200, seed: int = 0,
                   temperature: float = 0.8, top_k: int | None = 50) -> list[str]:
    device = next(model.parameters()).device
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for p in prompts:
        idx = torch.tensor([[tok.eot_id] + tok.encode_ordinary(p)], device=device)
        res = generate(model, idx, max_new_tokens, temperature, top_k, g, stop_id=tok.eot_id)
        ids = [i for i in res[0, 1:].tolist() if i != tok.eot_id]
        out.append(tok.decode(ids))
    return out


def main():
    from src.train import load_model_from_ckpt
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer/bpe.json")
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    model = load_model_from_ckpt(args.ckpt)
    tok = BPETokenizer.load(args.tokenizer)
    for s in sample_stories(model, tok, args.prompt or ["Once upon a time"], args.n, args.seed):
        print(s, "\n---")


if __name__ == "__main__":
    main()
