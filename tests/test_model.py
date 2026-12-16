import math

import pytest
import torch
import torch.nn.functional as F

from src.model.gpt import GPT, GPTConfig
from src.model.layers import Attention, RMSNorm, apply_rope, rope_tables, swiglu_hidden

XL = dict(d_model=384, n_layers=6, n_heads=6, ctx_len=256, vocab_size=4096)
SMALL = dict(d_model=64, n_layers=2, n_heads=4, ctx_len=32, vocab_size=256)


def test_step0_loss_near_ln_vocab():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**XL)).eval()
    x = torch.randint(0, 4096, (4, 256))
    y = torch.randint(0, 4096, (4, 256))
    with torch.no_grad():
        _, loss = model(x, y)
    assert abs(loss.item() - math.log(4096)) < 0.2, loss.item()


def test_xl_param_count():
    n = GPT(GPTConfig(**XL)).num_params()
    assert swiglu_hidden(384) == 1024
    assert abs(n - 12 * 6 * 384 ** 2) / (12 * 6 * 384 ** 2) < 0.05, n


def test_rmsnorm_matches_torch():
    torch.manual_seed(0)
    ours = RMSNorm(64, eps=1e-6)
    ref = torch.nn.RMSNorm(64, eps=1e-6)
    with torch.no_grad():
        w = torch.randn(64)
        ours.weight.copy_(w)
        ref.weight.copy_(w)
    x = torch.randn(3, 7, 64) * 5
    torch.testing.assert_close(ours(x), ref(x), atol=1e-5, rtol=1e-5)


def test_hand_attention_matches_sdpa():
    torch.manual_seed(0)
    a = Attention(128, 4, use_sdpa=False)
    b = Attention(128, 4, use_sdpa=True)
    b.load_state_dict(a.state_dict())
    cos, sin = rope_tables(32, 50)
    x = torch.randn(2, 50, 128)
    torch.testing.assert_close(a(x, cos, sin), b(x, cos, sin), atol=1e-5, rtol=1e-5)
    # also the whole model, both paths
    torch.manual_seed(1)
    m1 = GPT(GPTConfig(**SMALL, use_sdpa=False))
    m2 = GPT(GPTConfig(**SMALL, use_sdpa=True))
    m2.load_state_dict(m1.state_dict())
    idx = torch.randint(0, 256, (2, 32))
    torch.testing.assert_close(m1(idx)[0], m2(idx)[0], atol=1e-5, rtol=1e-5)


def test_rope_relative_property():
    torch.manual_seed(0)
    D, T, shift = 32, 40, 17
    cos, sin = rope_tables(D, T + shift)
    q = torch.randn(1, 1, T, D)
    k = torch.randn(1, 1, T, D)
    s0 = apply_rope(q, cos[:T], sin[:T]) @ apply_rope(k, cos[:T], sin[:T]).transpose(-1, -2)
    s1 = apply_rope(q, cos[shift:], sin[shift:]) @ apply_rope(k, cos[shift:], sin[shift:]).transpose(-1, -2)
    torch.testing.assert_close(s0, s1, atol=1e-4, rtol=1e-4)
    # and it is not the identity: positions do change raw scores vs. no rope
    assert not torch.allclose(s0, q @ k.transpose(-1, -2), atol=1e-3)


@pytest.mark.parametrize("sdpa", [False, True])
def test_causality(sdpa):
    torch.manual_seed(0)
    model = GPT(GPTConfig(**SMALL, use_sdpa=sdpa)).eval()
    idx = torch.randint(0, 256, (1, 32))
    t = 20
    idx2 = idx.clone()
    idx2[0, t] = (idx[0, t] + 1) % 256
    with torch.no_grad():
        a, b = model(idx)[0], model(idx2)[0]
    torch.testing.assert_close(a[:, :t], b[:, :t], atol=1e-6, rtol=0)
    assert not torch.allclose(a[:, t:], b[:, t:])


def test_hooks_residuals_reproduce_forward():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**{**SMALL, "n_layers": 3})).eval()
    idx = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        ref = model(idx)[0]
        with model.hooked(store=True) as h:
            out = model(idx)[0]
        torch.testing.assert_close(out, ref)
        assert h.cache["pattern.0"].shape == (2, 4, 32, 32)
        assert h.cache["head_out.1"].shape == (2, 32, 4, 64)
        for l in range(4):
            # continuing from the stored residual at block l reproduces the logits
            cont = model(None, start_layer=l, resid=h.cache[f"resid_pre.{l}"])[0]
            torch.testing.assert_close(cont, ref, atol=1e-5, rtol=1e-5)
        # residual after block l = residual before + attention (sum of heads) + mlp; check the attention part
        blk = model.blocks[0]
        r0 = h.cache["resid_pre.0"]
        attn_out = blk.attn(blk.norm1(r0), model.rope_cos[:32], model.rope_sin[:32])
        torch.testing.assert_close(h.cache["head_out.0"].sum(2), attn_out, atol=1e-5, rtol=1e-5)


def test_head_ablation_changes_output_and_matches_manual():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**SMALL)).eval()
    idx = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        ref = model(idx)[0]
        with model.hooked() as h:
            h.head_edits[1] = {i: None for i in range(4)}
            abl = model(idx)[0]
        assert not torch.allclose(ref, abl, atol=1e-4)
        # zero-ablating all heads of layer 1 == removing the attention sublayer of block 1 by hand
        with model.hooked(store=True) as h:
            model(idx)
        r1 = h.cache["resid_pre.1"]
        blk = model.blocks[1]
        manual = r1 + blk.mlp(blk.norm2(r1))
        manual_logits = model(None, start_layer=2, resid=manual)[0]
        torch.testing.assert_close(abl, manual_logits, atol=1e-5, rtol=1e-5)


def test_resid_fn_adds_vector():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**SMALL)).eval()
    idx = torch.randint(0, 256, (1, 32))
    v = torch.randn(64)
    with torch.no_grad(), model.hooked(store=True) as h:
        model(idx)
        base = h.cache["resid_pre.1"].clone()
        h.cache.clear()
        h.resid_fns[1] = lambda x: x + v
        model(idx)
        torch.testing.assert_close(h.cache["resid_pre.1"], base + v)
