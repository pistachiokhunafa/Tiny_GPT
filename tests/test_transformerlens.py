"""Optional Phase 4 cross-check: our GPT weights loaded into TransformerLens HookedTransformer give the same logits.

TransformerLens is a reference only (never the implementation). Skipped when it is not installed.
"""
from pathlib import Path

import pytest
import torch

tl = pytest.importorskip("transformer_lens")

from src.model.gpt import GPT, GPTConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
XL_CKPT = ROOT / "checkpoints" / "xl_baseline" / "ckpt_latest.pt"


def to_hooked(model: GPT):
    c = model.cfg
    H, D = c.n_heads, c.d_model // c.n_heads
    cfg = tl.HookedTransformerConfig(
        d_model=c.d_model, n_layers=c.n_layers, n_heads=H, d_head=D, d_mlp=c.hidden, d_vocab=c.vocab_size,
        n_ctx=c.ctx_len, act_fn="silu", gated_mlp=True, normalization_type="RMS", eps=c.norm_eps,
        positional_embedding_type="rotary", rotary_dim=D, rotary_base=int(c.rope_base), rotary_adjacent_pairs=False,
        default_prepend_bos=False, dtype=torch.float32, device="cpu")
    hm = tl.HookedTransformer(cfg)
    sd = {}
    sd["embed.W_E"] = model.tok_emb.weight.data
    sd["unembed.W_U"] = model.tok_emb.weight.data.t()          # tied
    sd["unembed.b_U"] = torch.zeros(c.vocab_size)
    sd["ln_final.w"] = model.norm_f.weight.data
    for l, b in enumerate(model.blocks):
        p = f"blocks.{l}."
        sd[p + "ln1.w"] = b.norm1.weight.data
        sd[p + "ln2.w"] = b.norm2.weight.data
        for name, lin in (("W_Q", b.attn.wq), ("W_K", b.attn.wk), ("W_V", b.attn.wv)):
            sd[p + "attn." + name] = lin.weight.data.view(H, D, c.d_model).transpose(1, 2)   # (H, d_model, D)
        sd[p + "attn.W_O"] = b.attn.wo.weight.data.view(c.d_model, H, D).permute(1, 2, 0)    # (H, D, d_model)
        for bn in ("b_Q", "b_K", "b_V"):
            sd[p + "attn." + bn] = torch.zeros(H, D)
        sd[p + "attn.b_O"] = torch.zeros(c.d_model)
        sd[p + "mlp.W_gate"] = b.mlp.w1.weight.data.t()
        sd[p + "mlp.W_in"] = b.mlp.w3.weight.data.t()
        sd[p + "mlp.W_out"] = b.mlp.w2.weight.data.t()
        sd[p + "mlp.b_in"] = torch.zeros(c.hidden)
        sd[p + "mlp.b_out"] = torch.zeros(c.d_model)
    missing, unexpected = hm.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith(("IGNORE", "mask", "rotary_sin", "rotary_cos"))]
    assert not missing and not unexpected, (missing, unexpected)
    return hm.eval()


def check(model: GPT, atol: float):
    model = model.float().eval()
    hm = to_hooked(model)
    idx = torch.randint(0, model.cfg.vocab_size - 1, (2, model.cfg.ctx_len))
    with torch.no_grad():
        ours = model(idx)[0]
        theirs = hm(idx)
    diff = (ours - theirs).abs().max().item()
    assert diff < atol, diff
    return diff


def test_random_small_model_matches_transformerlens():
    torch.manual_seed(0)
    check(GPT(GPTConfig(d_model=64, n_layers=2, n_heads=4, ctx_len=32, vocab_size=128)), atol=1e-4)


@pytest.mark.skipif(not XL_CKPT.exists(), reason="needs the trained XL checkpoint")
def test_trained_xl_matches_transformerlens():
    from src.train import load_model_from_ckpt
    torch.manual_seed(0)
    diff = check(load_model_from_ckpt(XL_CKPT, "cpu"), atol=1e-4)
    print(f"max |logit diff| ours vs TransformerLens on trained XL: {diff:.2e}")
