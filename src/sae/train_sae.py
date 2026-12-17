"""Train several SAEs at once on one stream of activations from the frozen LM.

    python -m src.sae.train_sae --config configs/sae/main.yaml [--resume]
    python -m src.sae.train_sae --config configs/sae/l1_calibrate.yaml   # short run to choose L1 lambdas

Activations: residual stream entering block `layer`, produced on the fly (never stored to disk) from random
windows of the TRAIN split, excluding the first position of each window (attention sink) and the held-out
slice (last `holdout_frac` of train.bin, used only by eval_sae.py). Scaled by one constant so that the mean
L2 norm is sqrt(d_in); the constant is computed once from a sample and saved with every SAE.
All SAEs see the same batches, so the LM forward pass is shared.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.sae.sae import SAE, SAEConfig
from src.utils import ROOT, get_amp_settings, git_hash, set_seed


@dataclasses.dataclass
class SAETrainConfig:
    run_id: str = "sae_main"
    lm_ckpt: str = "checkpoints/main_xl/ckpt_latest.pt"
    layer: int = 4                      # residual entering block 4 (0-based) of 6
    saes: list = dataclasses.field(default_factory=list)   # list of {name, **SAEConfig fields}
    total_tokens: int = 100_000_000
    batch_tokens: int = 4096
    lr: float = 3e-4
    warmup_steps: int = 1000
    decay_frac: float = 0.2             # linear decay to 0 over the last 20% of steps
    l1_warmup_frac: float = 0.05
    buffer_tokens: int = 1_000_000
    lm_batch: int = 64                  # sequences per LM forward
    ctx_len: int = 256
    holdout_frac: float = 0.025
    norm_sample_tokens: int = 200_000
    log_every: int = 200
    ckpt_every: int = 2000
    seed: int = 0


def load_cfg(path) -> SAETrainConfig:
    raw = yaml.safe_load(Path(path).read_text())
    return SAETrainConfig(**raw)


def train_region(n_tokens: int, holdout_frac: float) -> tuple[int, int]:
    end = int(n_tokens * (1 - holdout_frac))
    return 0, end


def holdout_region(n_tokens: int, holdout_frac: float) -> tuple[int, int]:
    return int(n_tokens * (1 - holdout_frac)), n_tokens


class ActivationSource:
    """Random windows from a token region -> residual activations at `layer`, position 0 dropped."""

    def __init__(self, model, data: np.memmap, region: tuple[int, int], layer: int, ctx: int, batch: int,
                 device, seed: int):
        self.model, self.data, self.region, self.layer = model, data, region, layer
        self.ctx, self.batch, self.device = ctx, batch, device
        self.rng = np.random.default_rng(seed)
        self.amp = get_amp_settings(device)
        self.scale = 1.0

    @torch.no_grad()
    def raw_batch(self) -> torch.Tensor:
        lo, hi = self.region
        ix = self.rng.integers(lo, hi - self.ctx, self.batch)
        idx = torch.from_numpy(np.stack([self.data[i:i + self.ctx] for i in ix]).astype(np.int64)).to(self.device)
        with self.amp.autocast():
            r = self.model.resid_at(idx, self.layer)
        return r[:, 1:].reshape(-1, r.shape[-1]).float()

    def take(self, n: int) -> torch.Tensor:
        """n scaled activation rows, written into one preallocated tensor (no concatenation spike)."""
        out, got = None, 0
        while got < n:
            a = self.raw_batch()
            if out is None:
                out = torch.empty(n, a.shape[1], device=a.device)
            m = min(a.shape[0], n - got)
            out[got:got + m] = a[:m] * self.scale
            got += m
        return out

    def fit_scale(self, n: int) -> float:
        a = self.take(n) / self.scale
        self.scale = math.sqrt(a.shape[1]) / a.norm(dim=1).mean().item()
        return self.scale


class ShuffleBuffer:
    """Rows are served in random order; once half the buffer has been served, those rows are replaced
    with fresh activations and the order is reshuffled."""

    def __init__(self, src: ActivationSource, size: int, batch: int, seed: int):
        self.src, self.size, self.batch = src, size, batch
        self.g = torch.Generator(device=src.device).manual_seed(seed)
        self.buf = src.take(size)
        self._reshuffle()

    def _reshuffle(self):
        self.perm = torch.randperm(self.size, device=self.buf.device, generator=self.g)
        self.ptr = 0

    def next(self) -> torch.Tensor:
        if self.ptr + self.batch > self.size // 2:
            used = self.perm[: self.ptr]
            self.buf[used] = self.src.take(len(used))
            self._reshuffle()
        i = self.perm[self.ptr: self.ptr + self.batch]
        self.ptr += self.batch
        return self.buf[i]


def lr_mult(step: int, total: int, warmup: int, decay_frac: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step >= decay_start:
        return max(0.0, (total - step) / max(1, total - decay_start))
    return 1.0


def load_lm(path, device):
    from src.train import load_model_from_ckpt
    m = load_model_from_ckpt(path, device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def save_sae(path: Path, sae: SAE, name: str, cfg: SAETrainConfig, scale: float, step: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "sae_cfg": dataclasses.asdict(sae.cfg), "state": sae.state_dict(),
                "scale": scale, "layer": cfg.layer, "lm_ckpt": cfg.lm_ckpt, "step": step,
                "tokens": step * cfg.batch_tokens, "git_hash": git_hash()}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def load_sae(path, device="cpu") -> tuple[SAE, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    sae = SAE(SAEConfig(**obj["sae_cfg"]))
    sae.load_state_dict(obj["state"])
    return sae.to(device).eval(), obj


def train(cfg: SAETrainConfig, resume: bool = False, device: str | None = None, quiet: bool = False) -> dict:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(cfg.seed)
    lm = load_lm(ROOT / cfg.lm_ckpt, device)
    data = np.memmap(ROOT / "data" / "train.bin", dtype=np.uint16, mode="r")
    src = ActivationSource(lm, data, train_region(len(data), cfg.holdout_frac), cfg.layer, cfg.ctx_len,
                           cfg.lm_batch, device, cfg.seed)

    ck_dir = ROOT / "checkpoints" / "sae" / cfg.run_id
    run_dir = ROOT / "runs" / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = ck_dir / "train_state.pt"

    names = [s["name"] for s in cfg.saes]
    saes = {s["name"]: SAE(SAEConfig(**{k: v for k, v in s.items() if k != "name"})).to(device) for s in cfg.saes}
    opts = {n: torch.optim.Adam(saes[n].parameters(), lr=cfg.lr, betas=(0.9, 0.999)) for n in names}
    total_steps = cfg.total_tokens // cfg.batch_tokens
    start = 0
    if resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        for n in names:
            saes[n].load_state_dict(st["saes"][n])
            opts[n].load_state_dict(st["opts"][n])
        src.scale, start = st["scale"], st["step"]
        src.rng.bit_generator.state = st["src_rng"]
        print(f"resumed at step {start}", flush=True)
    else:
        scale = src.fit_scale(cfg.norm_sample_tokens)
        if not quiet:
            print(f"activation scale {scale:.6f}", flush=True)

    buf = ShuffleBuffer(src, cfg.buffer_tokens, cfg.batch_tokens, cfg.seed + start)
    if start == 0:
        mean = buf.buf.mean(0)
        for s in saes.values():
            s.b_dec.data.copy_(mean)     # decoder bias starts at the data mean

    (run_dir / "config.yaml").write_text(yaml.safe_dump({**dataclasses.asdict(cfg), "scale": src.scale,
                                                         "git_hash": git_hash(), "total_steps": total_steps}))
    logs = {}
    for n in names:
        p = run_dir / f"{n}.csv"
        keep = [r for r in csv.DictReader(open(p))] if (start and p.exists()) else []
        keep = [r for r in keep if int(r["step"]) <= start]
        f = open(p, "w", newline="")
        w = csv.DictWriter(f, fieldnames=["step", "tokens", "mse", "fvu", "l0", "dead_frac", "aux", "l1", "lr"])
        w.writeheader(); w.writerows(keep); f.flush()
        logs[n] = (f, w)

    t0 = time.time()
    last = {}
    for step in range(start, total_steps):
        x = buf.next()
        var = (x - x.mean(0)).pow(2).sum(-1).mean()
        lr = cfg.lr * lr_mult(step, total_steps, cfg.warmup_steps, cfg.decay_frac)
        l1_scale = min(1.0, (step + 1) / max(1, int(cfg.l1_warmup_frac * total_steps)))
        for n in names:
            sae, opt = saes[n], opts[n]
            for g in opt.param_groups:
                g["lr"] = lr
            loss, st = sae.loss(x, l1_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            sae.remove_parallel_grad()
            opt.step()
            sae.normalize_decoder()
            if (step + 1) % cfg.log_every == 0 or step + 1 == total_steps:
                row = {"step": step + 1, "tokens": (step + 1) * cfg.batch_tokens, "mse": round(st["mse"].item(), 5),
                       "fvu": round((st["mse"] / var).item(), 5), "l0": round(st["l0"].item(), 2),
                       "dead_frac": round(sae.dead_fraction(), 4),
                       "aux": round(st["aux"].item(), 5) if "aux" in st else "",
                       "l1": round(st["l1"].item(), 5) if "l1" in st else "", "lr": lr}
                logs[n][1].writerow(row); logs[n][0].flush()
                last[n] = row
        if (step + 1) % cfg.log_every == 0 and not quiet:
            rate = (step + 1 - start) * cfg.batch_tokens / (time.time() - t0)
            print(f"step {step + 1}/{total_steps} {rate:,.0f} tok/s | " +
                  " | ".join(f"{n}: L0 {last[n]['l0']} FVU {last[n]['fvu']} dead {last[n]['dead_frac']}" for n in names),
                  flush=True)
        if (step + 1) % cfg.ckpt_every == 0 or step + 1 == total_steps:
            ck_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"saes": {n: saes[n].state_dict() for n in names}, "opts": {n: opts[n].state_dict() for n in names},
                        "scale": src.scale, "step": step + 1, "src_rng": src.rng.bit_generator.state},
                       state_path.with_suffix(".tmp"))
            state_path.with_suffix(".tmp").replace(state_path)
            for n in names:
                save_sae(ck_dir / f"{n}.pt", saes[n], n, cfg, src.scale, step + 1)
    for f, _ in logs.values():
        f.close()
    return last


def choose_l1_lambdas(run_id: str, targets=(10, 30, 70, 150)) -> dict:
    """From a calibration run (several lambdas, short budget), interpolate log(lambda) vs log(L0)
    to hit each target L0. Returns {target: lambda}."""
    cfg = yaml.safe_load((ROOT / "runs" / run_id / "config.yaml").read_text())
    pts = []
    for s in cfg["saes"]:
        rows = list(csv.DictReader(open(ROOT / "runs" / run_id / f"{s['name']}.csv")))
        l0 = float(np.mean([float(r["l0"]) for r in rows[-5:]]))
        pts.append((s["l1_coeff"], l0))
    pts.sort(key=lambda p: p[1])
    l0s = np.log([p[1] for p in pts])
    lams = np.log([p[0] for p in pts])
    # L0 falls as lambda rises; np.interp needs increasing x
    out = {t: float(np.exp(np.interp(math.log(t), l0s, lams))) for t in targets}
    (ROOT / "results" / "sae_l1_calibration.json").write_text(json.dumps(
        {"points_lambda_l0": pts, "chosen": out,
         "note": "short calibration run on train-split activations; L0 measured over its last 5 logs"}, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True   # SAE matmuls in TF32: ~2-3x faster on the L4
    torch.backends.cudnn.allow_tf32 = True
    train(load_cfg(ROOT / args.config), args.resume)


if __name__ == "__main__":
    main()
