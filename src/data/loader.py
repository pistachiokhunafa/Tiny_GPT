"""Random contiguous windows from a uint16 token memmap.

With on_device=True the whole token file is copied once to the device as int16 (ids < 4096 fit losslessly,
~1 GB for TinyStories train) and windows are gathered there: no per-step host->device copies.
Window positions always come from the same numpy RNG, so both modes draw identical batches.
"""
from __future__ import annotations

import numpy as np
import torch


class MemmapLoader:
    def __init__(self, path, ctx_len: int, batch_size: int, device: str = "cpu", seed: int = 0,
                 on_device: bool = False):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.data) < ctx_len + 1:
            raise ValueError("token file shorter than one window")
        self.ctx_len = ctx_len
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.dev_data = None
        if on_device:
            assert int(self.data.max()) < 32768, "ids must fit in int16 for on-device storage"
            # np.array makes a writable host copy (silences the non-writable warning), then one copy to the device
            self.dev_data = torch.from_numpy(np.array(self.data).view(np.int16)).to(self.device)
            self.offsets = torch.arange(ctx_len + 1, device=self.device)

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.ctx_len + 1
        ix = self.rng.integers(0, len(self.data) - n + 1, size=self.batch_size)
        if self.dev_data is not None:
            idx = torch.from_numpy(ix).to(self.device)[:, None] + self.offsets
            t = self.dev_data[idx].long()
            return t[:, :-1], t[:, 1:]
        buf = np.stack([self.data[i:i + n] for i in ix]).astype(np.int64)
        t = torch.from_numpy(buf)
        x, y = t[:, :-1], t[:, 1:]
        if self.device.type == "cuda":
            return (x.pin_memory().to(self.device, non_blocking=True),
                    y.pin_memory().to(self.device, non_blocking=True))
        return x.to(self.device), y.to(self.device)

    # RNG state, so a resumed run draws the same batches
    def state_dict(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]
