import pytest
import torch

from src.model.gpt import GPT, GPTConfig
from src.sae.eval_sae import ce_recovered, spliced_loss
from src.sae.sae import SAE, SAEConfig
from src.sae.train_sae import lr_mult
from src.utils import get_amp_settings


@pytest.mark.parametrize("k", [16, 32, 64, 128])
def test_topk_exactly_k_active(k):
    torch.manual_seed(0)
    sae = SAE(SAEConfig(d_in=384, n_latents=6144, kind="topk", k=k))
    z = sae.encode(torch.randn(256, 384))
    assert ((z > 0).sum(-1) == k).all()


def test_decoder_unit_norm_after_each_step():
    torch.manual_seed(0)
    for kind in ("topk", "l1"):
        sae = SAE(SAEConfig(d_in=32, n_latents=128, kind=kind, k=4, l1_coeff=1e-2, dead_tokens=64))
        opt = torch.optim.Adam(sae.parameters(), lr=1e-2)
        for _ in range(20):
            x = torch.randn(64, 32) * 3
            loss, _ = sae.loss(x)
            opt.zero_grad(); loss.backward(); sae.remove_parallel_grad(); opt.step(); sae.normalize_decoder()
            torch.testing.assert_close(sae.W_dec.norm(dim=1), torch.ones(128), atol=1e-5, rtol=0)


def test_parallel_grad_removed():
    torch.manual_seed(0)
    sae = SAE(SAEConfig(d_in=16, n_latents=32, kind="l1"))
    loss, _ = sae.loss(torch.randn(8, 16))
    loss.backward()
    sae.remove_parallel_grad()
    dots = (sae.W_dec.grad * sae.W_dec).sum(1)
    assert dots.abs().max() < 1e-6


def test_identity_like_init_reconstructs_perfectly():
    """k = d_in with W = [I; -I]: for each dim exactly one of +x_i, -x_i is positive, so top-k keeps them all."""
    d = 24
    sae = SAE(SAEConfig(d_in=d, n_latents=2 * d, kind="topk", k=d))
    with torch.no_grad():
        eye = torch.eye(d)
        sae.W_dec.copy_(torch.cat([eye, -eye]))
        sae.W_enc.copy_(torch.cat([eye, -eye]).t())
        sae.b_enc.zero_(); sae.b_dec.zero_()
    x = torch.randn(100, d)
    x_hat, z, _ = sae(x)
    torch.testing.assert_close(x_hat, x, atol=1e-6, rtol=0)


def test_ce_recovered_endpoints():
    torch.manual_seed(0)
    lm = GPT(GPTConfig(d_model=32, n_layers=3, n_heads=2, ctx_len=32, vocab_size=128)).eval()
    idx = torch.randint(0, 128, (4, 32))
    amp = get_amp_settings("cpu")
    clean = spliced_loss(lm, idx, 2, None, amp)[0].item()
    ident = spliced_loss(lm, idx, 2, lambda r: r, amp)[0].item()
    zero = spliced_loss(lm, idx, 2, lambda r: torch.zeros_like(r), amp)[0].item()
    assert ce_recovered(clean, ident, zero) == pytest.approx(1.0, abs=1e-6)
    assert ce_recovered(clean, zero, zero) == pytest.approx(0.0, abs=1e-12)
    # a real (untrained) SAE lands somewhere in between or below, and the splice really changes the loss
    sae = SAE(SAEConfig(d_in=32, n_latents=64, kind="topk", k=4))
    noisy = spliced_loss(lm, idx, 2, lambda r: sae(r)[0], amp)[0].item()
    assert noisy != clean


def test_auxk_activates_for_dead_latents():
    torch.manual_seed(0)
    sae = SAE(SAEConfig(d_in=16, n_latents=64, kind="topk", k=2, aux_k=8, dead_tokens=10))
    sae.since_fired.fill_(100)           # everything dead
    loss, st = sae.loss(torch.randn(32, 16))
    assert "aux" in st and st["aux"] > 0


def test_batchtopk_keeps_k_per_token_on_average():
    torch.manual_seed(0)
    sae = SAE(SAEConfig(d_in=64, n_latents=512, kind="batchtopk", k=8)).train()
    z = sae.encode(torch.randn(128, 64))
    assert (z > 0).sum().item() == 8 * 128


def test_sae_lr_schedule():
    assert lr_mult(0, 1000, 100, 0.2) == pytest.approx(0.01)
    assert lr_mult(500, 1000, 100, 0.2) == 1.0
    assert lr_mult(900, 1000, 100, 0.2) == pytest.approx(0.5)
    assert lr_mult(999, 1000, 100, 0.2) == pytest.approx(0.005)
