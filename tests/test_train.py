import json

import numpy as np
import torch

from src.model.gpt import GPT, GPTConfig
from src.optim.adamw import AdamW, param_groups
from src.train import TrainConfig, train


def make_data(d, n=50_000, vocab=256):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rng.integers(0, vocab, n).astype(np.uint16).tofile(d / "train.bin")
    rng.integers(0, vocab, n // 10).astype(np.uint16).tofile(d / "val.bin")
    (d / "meta.json").write_text(json.dumps({"vocab_size": vocab, "train_tokens": n, "val_tokens": n // 10}))


def tiny_cfg(tmp_path, run_id):
    return TrainConfig(
        run_id=run_id, model=dict(d_model=32, n_layers=2, n_heads=2, ctx_len=16),
        data_dir=str(tmp_path / "data"), out_dir=str(tmp_path / "ckpt"), runs_dir=str(tmp_path / "runs"),
        batch_size=4, grad_accum=2, max_steps=50, lr=3e-3, eval_every=20, eval_batches=2, log_every=5,
        ckpt_every=1000, sample_prompts=[], seed=0, device="auto", compile=False, wandb=False,  # auto: CUDA on the node
    )


def test_overfit_one_batch():
    torch.manual_seed(0)
    model = GPT(GPTConfig(d_model=128, n_layers=2, n_heads=4, ctx_len=32, vocab_size=256))
    opt = AdamW(param_groups(model, 0.0), lr=3e-3)
    x = torch.randint(0, 256, (8, 32))
    y = torch.randint(0, 256, (8, 32))
    for _ in range(400):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if loss.item() < 0.1:
            break
    assert loss.item() < 0.1, loss.item()


def test_resume_matches_uninterrupted(tmp_path):
    make_data(tmp_path / "data")
    full = train(tiny_cfg(tmp_path, "full"), quiet=True)
    first = train(tiny_cfg(tmp_path, "split"), stop_at=25, quiet=True)
    second = train(tiny_cfg(tmp_path, "split"), resume=True, quiet=True)
    assert len(full) == 50 and len(first) == 25 and len(second) == 25
    np.testing.assert_allclose(first + second, full, rtol=0, atol=1e-6)
    rows = (tmp_path / "runs" / "split" / "metrics.csv").read_text().strip().splitlines()
    assert rows[0].startswith("step,") and rows[-1].startswith("50,")


def test_training_reduces_loss_on_structured_data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    seq = np.tile(np.arange(64, dtype=np.uint16), 2000)     # perfectly predictable sequence
    seq.tofile(d / "train.bin")
    seq[:5000].tofile(d / "val.bin")
    (d / "meta.json").write_text(json.dumps({"vocab_size": 256, "train_tokens": len(seq), "val_tokens": 5000}))
    cfg = tiny_cfg(tmp_path, "learn")
    cfg.max_steps = 200
    losses = train(cfg, quiet=True)
    assert np.mean(losses[-10:]) < 0.5 * losses[0], (losses[0], losses[-10:])


def test_resume_logs_have_no_duplicate_steps(tmp_path):
    make_data(tmp_path / "data")
    cfg = tiny_cfg(tmp_path, "dup")
    cfg.ckpt_every = 10
    cfg.sample_prompts = []
    train(cfg, stop_at=35, quiet=True)            # metrics logged to 35, last checkpoint saved at 35
    # simulate a crash after the step-35 checkpoint: extra rows beyond it in the CSV
    import csv as _csv
    p = tmp_path / "runs" / "dup" / "metrics.csv"
    with open(p, "a", newline="") as f:
        f.write("40,0,9.9,,0,0,0,\n")
    train(cfg, resume=True, quiet=True)
    steps = [int(r["step"]) for r in _csv.DictReader(open(p))]
    assert steps == sorted(set(steps)) and steps[-1] == 50


def test_resume_without_checkpoint_starts_fresh_log(tmp_path):
    make_data(tmp_path / "data")
    cfg = tiny_cfg(tmp_path, "fresh")
    run_dir = tmp_path / "runs" / "fresh"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.csv").write_text("step,tokens\n250,1\n")   # leftover from a crashed attempt
    losses = train(cfg, resume=True, quiet=True)
    assert len(losses) == 50
    import csv as _csv
    steps = [int(r["step"]) for r in _csv.DictReader(open(run_dir / "metrics.csv"))]
    assert steps[0] == 5 and 250 not in steps
