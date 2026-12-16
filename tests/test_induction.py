from pathlib import Path

import pytest
import torch

from src.analysis.induction import HALF, head_scores, loss_with_ablation, per_position_loss, repeated_tokens
from src.model.gpt import GPT, GPTConfig
from src.train import TrainConfig, load_model_from_ckpt, train

ROOT = Path(__file__).resolve().parents[1]


def test_repeated_tokens_layout():
    idx = repeated_tokens(4, 4096, 4095, 0, "cpu")
    assert idx.shape == (4, 1 + 2 * HALF)
    assert (idx[:, 0] == 4095).all() and (idx[:, 1:] < 4095).all()
    assert torch.equal(idx[:, 1:HALF + 1], idx[:, HALF + 1:])


@pytest.mark.skipif(not (ROOT / "data" / "train.bin").exists(), reason="needs data/train.bin")
def test_one_layer_control_has_low_induction_scores(tmp_path):
    """Induction needs two layers (a previous-token head feeding a later head). A 1-layer model trained
    briefly on real text must score low; if it scores high, the scoring code is wrong."""
    cfg = TrainConfig(run_id="ctl1", model=dict(d_model=64, n_layers=1, n_heads=4, ctx_len=128),
                      data_dir=str(ROOT / "data"), out_dir=str(tmp_path / "ck"), runs_dir=str(tmp_path / "runs"),
                      batch_size=16, max_steps=300, lr=3e-3, eval_every=300, eval_batches=2, log_every=50,
                      ckpt_every=300, sample_prompts=[], device="auto", compile=False, wandb=False)
    train(cfg, quiet=True)
    model = load_model_from_ckpt(tmp_path / "ck" / "ctl1" / "ckpt_latest.pt", "cpu")
    idx = repeated_tokens(32, 4096, 4095, 0, "cpu")
    ind, prev = head_scores(model, idx)
    print(f"1-layer control: max induction score {ind.max():.4f}, max prev-token score {prev.max():.4f}")
    assert ind.max() < 0.15, ind


def test_zero_ablation_equals_manual_removal():
    torch.manual_seed(0)
    model = GPT(GPTConfig(d_model=64, n_layers=3, n_heads=4, ctx_len=128, vocab_size=512)).eval()
    idx = torch.randint(0, 511, (2, 101))
    l, hd = 1, 2
    with torch.no_grad():
        # hook path: replace head 1.2's z with an explicit zero vector of the right shape
        with model.hooked() as h:
            h.head_edits[l] = {hd: torch.zeros(model.cfg.d_model // model.cfg.n_heads)}
            hooked = model(idx)[0]
        # by hand: subtract that head's contribution from the residual after attention, then continue
        with model.hooked(store=True) as h:
            model(idx)
        r = h.cache[f"resid_pre.{l}"]
        blk = model.blocks[l]
        attn_out = h.cache[f"head_out.{l}"].sum(2)
        mid = r + attn_out - h.cache[f"head_out.{l}"][:, :, hd]
        post = mid + blk.mlp(blk.norm2(mid))
        manual = model(None, start_layer=l + 1, resid=post)[0]
    torch.testing.assert_close(hooked, manual, atol=1e-5, rtol=1e-5)
    # and None (zero-ablate) gives the same as the explicit zero vector
    with torch.no_grad(), model.hooked() as h:
        h.head_edits[l] = {hd: None}
        none_path = model(idx)[0]
    torch.testing.assert_close(none_path, hooked)


def test_ablation_helper_returns_halves():
    torch.manual_seed(0)
    model = GPT(GPTConfig(d_model=64, n_layers=2, n_heads=4, ctx_len=128, vocab_size=512)).eval()
    idx = repeated_tokens(4, 512, 511, 0, "cpu")
    f, s = loss_with_ablation(model, idx, [], None)
    assert f > 0 and s > 0
    assert per_position_loss(model, idx).shape == (2 * HALF,)
