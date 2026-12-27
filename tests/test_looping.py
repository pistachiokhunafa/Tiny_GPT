"""Weight sharing across depth (looped blocks)."""
import torch

from src.model.gpt import GPT, GPTConfig

SMALL = dict(d_model=64, n_heads=4, ctx_len=32, vocab_size=256)


def test_default_map_is_unlooped():
    cfg = GPTConfig(**SMALL, n_layers=3)
    assert cfg.layer_map == [0, 1, 2] and cfg.n_unique == 3


def test_looped_params_counted_once():
    plain4 = GPT(GPTConfig(**SMALL, n_layers=4)).num_params()
    looped = GPT(GPTConfig(**SMALL, n_layers=6, layer_map=[0, 1, 2, 1, 2, 3])).num_params()
    assert looped == plain4
    assert len(GPT(GPTConfig(**SMALL, n_layers=6, layer_map=[0] * 6)).blocks) == 1


def test_looped_forward_matches_manual_unroll():
    torch.manual_seed(0)
    m = GPT(GPTConfig(**SMALL, n_layers=6, layer_map=[0, 1, 2, 1, 2, 3])).eval()
    idx = torch.randint(0, 256, (2, 16))
    cos, sin = m.rope_cos[:16], m.rope_sin[:16]
    x = m.tok_emb(idx)
    for b in [0, 1, 2, 1, 2, 3]:
        x = m.blocks[b](x, cos, sin)
    with torch.no_grad():
        logits, _ = m(idx)
        assert torch.allclose(logits, m.logits_from_resid(x), atol=1e-5)


def test_hooks_keyed_by_application():
    torch.manual_seed(0)
    m = GPT(GPTConfig(**SMALL, n_layers=4, layer_map=[0, 0, 0, 0])).eval()
    idx = torch.randint(0, 256, (2, 16))
    with torch.no_grad(), m.hooked(store=True) as h:
        logits, _ = m(idx)
    # one pattern per pass, and passes differ because the input residual differs
    assert all(f"pattern.{l}" in h.cache for l in range(4))
    assert not torch.allclose(h.cache["pattern.0"], h.cache["pattern.1"])
    # resid_at agrees with the stored residual
    assert torch.allclose(m.resid_at(idx, 2), h.cache["resid_pre.2"], atol=1e-5)
    # ablating a head on pass 1 only changes the output but leaves pass 0 untouched
    with torch.no_grad(), m.hooked(store=True) as h2:
        h2.head_edits[1] = {0: None}
        logits2, _ = m(idx)
    assert torch.allclose(h2.cache["pattern.0"], h.cache["pattern.0"])
    assert not torch.allclose(logits, logits2)


def test_shared_block_gets_summed_gradient():
    torch.manual_seed(0)
    m = GPT(GPTConfig(**SMALL, n_layers=2, layer_map=[0, 0]))
    idx = torch.randint(0, 256, (2, 16))
    _, loss = m(idx, idx)
    loss.backward()
    assert m.blocks[0].attn.wq.weight.grad is not None
    assert m.blocks[0].attn.wq.weight.grad.abs().sum() > 0
