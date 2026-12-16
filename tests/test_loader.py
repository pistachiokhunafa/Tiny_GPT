import numpy as np
import torch

from src.data.loader import MemmapLoader


def test_loader_shift_dtype_shape(tmp_path):
    p = tmp_path / "toks.bin"
    np.arange(5000, dtype=np.uint16).tofile(p)
    ld = MemmapLoader(p, ctx_len=16, batch_size=4, seed=0)
    x, y = ld.get_batch()
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert x.dtype == torch.int64 and y.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y, x + 1)  # data is arange, so targets are inputs shifted by one
    assert int(y.max()) < 5000


def test_on_device_mode_draws_identical_batches(tmp_path):
    p = tmp_path / "toks.bin"
    np.random.default_rng(0).integers(0, 4096, 10000).astype(np.uint16).tofile(p)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = MemmapLoader(p, 8, 4, device=dev, seed=5)
    b = MemmapLoader(p, 8, 4, device=dev, seed=5, on_device=True)
    for _ in range(3):
        (xa, ya), (xb, yb) = a.get_batch(), b.get_batch()
        assert torch.equal(xa, xb) and torch.equal(ya, yb) and xb.dtype == torch.int64


def test_loader_resume_same_batches(tmp_path):
    p = tmp_path / "toks.bin"
    np.random.default_rng(0).integers(0, 4096, 10000).astype(np.uint16).tofile(p)
    a = MemmapLoader(p, 8, 2, seed=3)
    a.get_batch()
    state = a.state_dict()
    nxt = a.get_batch()
    b = MemmapLoader(p, 8, 2, seed=99)
    b.load_state_dict(state)
    assert torch.equal(b.get_batch()[0], nxt[0])
