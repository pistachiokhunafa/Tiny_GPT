import copy
import math

import pytest
import torch

from src.model.gpt import GPT, GPTConfig
from src.optim.adamw import AdamW, param_groups
from src.optim.schedule import lr_at


def test_adamw_matches_torch_100_steps():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)  # isolate the update rule from fp32 rounding drift
    try:
        m1 = GPT(GPTConfig(d_model=32, n_layers=2, n_heads=2, ctx_len=16, vocab_size=64))
        m2 = copy.deepcopy(m1)
        o1 = AdamW(param_groups(m1, 0.1), lr=3e-3, betas=(0.9, 0.95), eps=1e-8)
        o2 = torch.optim.AdamW(param_groups(m2, 0.1), lr=3e-3, betas=(0.9, 0.95), eps=1e-8)
        g = torch.Generator().manual_seed(1)
        for _ in range(100):
            x = torch.randint(0, 64, (4, 16), generator=g)
            y = torch.randint(0, 64, (4, 16), generator=g)
            for m, o in ((m1, o1), (m2, o2)):
                o.zero_grad()
                m(x, y)[1].backward()
                o.step()
        for (n, a), b in zip(m1.named_parameters(), m2.parameters()):
            assert (a - b).abs().max().item() < 1e-6, n
    finally:
        torch.set_default_dtype(torch.float32)


def test_adamw_fp32_close_to_torch():
    torch.manual_seed(0)
    m1 = GPT(GPTConfig(d_model=32, n_layers=2, n_heads=2, ctx_len=16, vocab_size=64))
    m2 = copy.deepcopy(m1)
    o1 = AdamW(param_groups(m1, 0.1), lr=1e-3)
    o2 = torch.optim.AdamW(param_groups(m2, 0.1), lr=1e-3, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(1)
    for _ in range(100):
        x = torch.randint(0, 64, (4, 16), generator=g)
        y = torch.randint(0, 64, (4, 16), generator=g)
        for m, o in ((m1, o1), (m2, o2)):
            o.zero_grad()
            m(x, y)[1].backward()
            o.step()
    worst = max((a - b).abs().max().item() for a, b in zip(m1.parameters(), m2.parameters()))
    assert worst < 1e-5, worst


def test_param_groups_no_decay_on_norm_and_embedding():
    m = GPT(GPTConfig(d_model=32, n_layers=2, n_heads=2, ctx_len=16, vocab_size=64))
    decay, no_decay = param_groups(m, 0.1)
    ids = {id(p) for p in no_decay["params"]}
    assert id(m.tok_emb.weight) in ids and id(m.norm_f.weight) in ids
    assert all(p.dim() == 2 for p in decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(m.parameters()))


def test_lr_schedule_values():
    peak, W, T = 1e-3, 20, 1000
    assert lr_at(0, peak, W, T) == pytest.approx(peak / W)
    assert lr_at(W - 1, peak, W, T) == pytest.approx(peak)           # end of warm-up
    assert lr_at(W, peak, W, T) == pytest.approx(peak)               # cosine starts at peak
    mid = W + (T - W) // 2
    assert lr_at(mid, peak, W, T) == pytest.approx(0.55 * peak)      # halfway: (peak + floor) / 2
    assert lr_at(T, peak, W, T) == pytest.approx(0.1 * peak)         # end: 10% of peak
    assert lr_at(T - 1, peak, W, T) == pytest.approx(0.1 * peak, rel=1e-3)
    vals = [lr_at(s, peak, W, T) for s in range(W, T)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))               # monotone decay
