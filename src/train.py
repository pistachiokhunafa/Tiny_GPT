"""Training loop: AMP, gradient accumulation, eval, sampling, checkpoint + resume, CSV/W&B logging.

Usage:
    python -m src.train --config configs/model_xl.yaml [--resume]
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.loader import MemmapLoader
from src.model.gpt import GPT, GPTConfig
from src.optim.adamw import AdamW, param_groups
from src.optim.schedule import lr_at
from src.utils import ROOT, get_amp_settings, git_hash, set_seed


@dataclasses.dataclass
class TrainConfig:
    run_id: str = "xl"
    model: dict = dataclasses.field(default_factory=dict)   # GPTConfig fields
    data_dir: str = "data"
    out_dir: str = "checkpoints"
    runs_dir: str = "runs"
    tokenizer: str = "checkpoints/tokenizer/bpe.json"
    batch_size: int = 64              # sequences per micro-batch
    grad_accum: int = 1
    total_tokens: int | None = None   # None = one full pass over train.bin
    max_steps: int | None = None      # overrides total_tokens when set
    lr: float = 2e-3
    min_lr_frac: float = 0.1
    warmup_frac: float = 0.02
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 500
    eval_batches: int = 20
    log_every: int = 10
    ckpt_every: int = 1000
    ckpt_fractions: list = dataclasses.field(default_factory=list)  # e.g. [0.01, 0.02, 0.05, ...] kept for Phase 4
    sample_prompts: list = dataclasses.field(default_factory=lambda: ["Once upon a time", "Lily and Tom"])
    sample_tokens: int = 120
    seed: int = 0
    device: str = "auto"
    compile: bool = True
    data_on_gpu: bool = True          # copy train.bin to the GPU once (int16, ~1 GB)
    wandb: bool = True
    wandb_project: str = "tinylm-sae"
    wandb_group: str = "phase-2"


def load_train_config(path) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    names = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = set(raw) - names
    if unknown:
        raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
    return TrainConfig(**raw)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def rng_state() -> dict:
    s = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_ckpt(path: Path, model, opt, scaler, step: int, loader, cfg: TrainConfig, extra: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = getattr(model, "_orig_mod", model)
    obj = {
        "model": raw.state_dict(),
        "model_cfg": dataclasses.asdict(raw.cfg),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "loader": loader.state_dict(),
        "rng": rng_state(),
        "train_cfg": dataclasses.asdict(cfg),
        "git_hash": git_hash(),
        **(extra or {}),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_model_from_ckpt(path, device: str | None = None) -> GPT:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**obj["model_cfg"]))
    model.load_state_dict(obj["model"])
    if device:
        model.to(device)
    return model.eval()


@torch.no_grad()
def evaluate(model, batches, amp) -> float:
    model.eval()
    losses = []
    for x, y in batches:
        with amp.autocast():
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


class Logger:
    """CSV always; W&B when enabled and available."""

    def __init__(self, run_dir: Path, cfg: TrainConfig, meta: dict, start_step: int):
        """start_step = step training continues from (0 = fresh run). Rows logged after that step by an
        earlier, interrupted attempt are dropped so the CSV never holds duplicate steps."""
        self.path = run_dir / "metrics.csv"
        self.fields = ["step", "tokens", "train_loss", "val_loss", "lr", "grad_norm", "tokens_per_sec", "gpu_mem_gb"]
        keep = []
        if start_step > 0 and self.path.exists():
            keep = [r for r in csv.DictReader(open(self.path)) if int(r["step"]) <= start_step]
        self.f = open(self.path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.fields)
        self.w.writeheader()
        self.w.writerows(keep)
        self.f.flush()
        samples = run_dir / "samples.md"
        if samples.exists():
            if start_step == 0:
                samples.unlink()
            else:  # drop sample sections written after the resume point
                parts = re.split(r"(?m)^(?=\n?## step )", samples.read_text())
                samples.write_text("".join(p for p in parts
                                           if not (m := re.search(r"## step (\d+)", p)) or int(m.group(1)) <= start_step))
        self.wandb = None
        if cfg.wandb:
            try:
                import wandb
                netrc = Path.home() / ".netrc"
                logged_in = bool(os.environ.get("WANDB_API_KEY")) or (
                    netrc.exists() and "api.wandb.ai" in netrc.read_text())
                # never block on a login prompt: without credentials, log offline (sync later with `wandb sync`)
                mode = os.environ.get("WANDB_MODE") or ("online" if logged_in else "offline")
                self.wandb = wandb.init(mode=mode, project=cfg.wandb_project, group=cfg.wandb_group, name=cfg.run_id,
                                        id=cfg.run_id, resume="allow", config={**dataclasses.asdict(cfg), **meta},
                                        tags=[cfg.run_id, meta.get("git_hash", "")])
            except Exception as e:  # not logged in / offline: keep going on CSV
                print(f"W&B unavailable ({type(e).__name__}: {e}); logging to CSV only", flush=True)

    def log(self, row: dict):
        self.w.writerow({k: row.get(k, "") for k in self.fields})
        self.f.flush()
        if self.wandb is not None:
            self.wandb.log({k: v for k, v in row.items() if v != "" and k != "step"}, step=row["step"])

    def close(self):
        self.f.close()
        if self.wandb is not None:
            self.wandb.finish()


def train(cfg: TrainConfig, resume: bool = False, stop_at: int | None = None, quiet: bool = False) -> list[float]:
    """Run training; returns per-step train losses for the steps run in this call.
    `stop_at` ends the call early (after that step), used to test resume."""
    device = resolve_device(cfg.device)
    amp = get_amp_settings(device)
    set_seed(cfg.seed)

    data_dir = ROOT / cfg.data_dir if not Path(cfg.data_dir).is_absolute() else Path(cfg.data_dir)
    meta_data = json.loads((data_dir / "meta.json").read_text())
    mcfg = GPTConfig(**{"vocab_size": meta_data["vocab_size"], **cfg.model})
    model = GPT(mcfg).to(device)

    tokens_per_step = cfg.batch_size * cfg.grad_accum * mcfg.ctx_len
    if cfg.max_steps is not None:
        max_steps = cfg.max_steps
    else:
        total = cfg.total_tokens or meta_data["train_tokens"]
        max_steps = total // tokens_per_step
    warmup = max(1, int(cfg.warmup_frac * max_steps))

    opt = AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))
    scaler = torch.amp.GradScaler("cuda") if amp.use_scaler else None
    loader = MemmapLoader(data_dir / "train.bin", mcfg.ctx_len, cfg.batch_size, str(device), seed=cfg.seed,
                          on_device=cfg.data_on_gpu and device.type == "cuda")
    # fixed validation batches, the same at every eval
    vl = MemmapLoader(data_dir / "val.bin", mcfg.ctx_len, cfg.batch_size, str(device), seed=1234)
    val_batches = [vl.get_batch() for _ in range(cfg.eval_batches)]

    out_root = ROOT / cfg.out_dir if not Path(cfg.out_dir).is_absolute() else Path(cfg.out_dir)
    runs_root = ROOT / cfg.runs_dir if not Path(cfg.runs_dir).is_absolute() else Path(cfg.runs_dir)
    ckpt_dir, run_dir = out_root / cfg.run_id, runs_root / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "ckpt_latest.pt"

    start = 0
    if resume and latest.exists():
        obj = torch.load(latest, map_location="cpu", weights_only=False)  # RNG states must stay on CPU
        model.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
        if scaler is not None and obj["scaler"] is not None:
            scaler.load_state_dict(obj["scaler"])
        loader.load_state_dict(obj["loader"])
        set_rng_state(obj["rng"])
        start = obj["step"]
        print(f"resumed from step {start}", flush=True)

    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    meta = {"git_hash": git_hash(), "gpu": gpu, "seed": cfg.seed, "max_steps": max_steps,
            "tokens_per_step": tokens_per_step, "non_embedding_params": model.num_params(),
            "total_params": model.num_params(False), "amp_dtype": str(amp.dtype)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"train": dataclasses.asdict(cfg),
                                                         "model": dataclasses.asdict(mcfg), "meta": meta}))
    logger = Logger(run_dir, cfg, meta, start)
    if not quiet:
        print(json.dumps(meta), flush=True)

    fwd = torch.compile(model) if (cfg.compile and device.type == "cuda") else model
    frac_steps = {max(1, int(f * max_steps)): f for f in cfg.ckpt_fractions}
    tok = None

    losses: list[float] = []
    model.train()
    t_last, tok_last = time.time(), 0
    for step in range(start, max_steps):
        lr = lr_at(step, cfg.lr, warmup, max_steps, cfg.min_lr_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for _ in range(cfg.grad_accum):
            x, y = loader.get_batch()
            with amp.autocast():
                _, loss = fwd(x, y)
            loss = loss / cfg.grad_accum
            loss_acc += loss.item()
            (scaler.scale(loss) if scaler else loss).backward()
        if scaler:
            scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss_acc)
        done = step + 1
        tok_last += tokens_per_step

        is_eval = done % cfg.eval_every == 0 or done == max_steps
        if done % cfg.log_every == 0 or is_eval:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t_last
            row = {"step": done, "tokens": done * tokens_per_step, "train_loss": round(loss_acc, 5),
                   "lr": lr, "grad_norm": round(gnorm, 4), "tokens_per_sec": round(tok_last / dt),
                   "gpu_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else ""}
            if is_eval:
                row["val_loss"] = round(evaluate(model, val_batches, amp), 5)
            logger.log(row)
            if not quiet:
                print(" ".join(f"{k}={v}" for k, v in row.items() if v != ""), flush=True)
            t_last, tok_last = time.time(), 0

        if is_eval and cfg.sample_prompts and not quiet:
            from src.sample import sample_stories
            from src.tokenizer.bpe import BPETokenizer
            tok = tok or BPETokenizer.load(ROOT / cfg.tokenizer)
            texts = sample_stories(model, tok, cfg.sample_prompts, cfg.sample_tokens, seed=0)
            model.train()
            with open(run_dir / "samples.md", "a") as f:
                f.write(f"\n## step {done} (val {row['val_loss']})\n\n" + "\n\n".join(f"> {t}" for t in texts) + "\n")

        if done % cfg.ckpt_every == 0 or done == max_steps:
            save_ckpt(latest, model, opt, scaler, done, loader, cfg)
        if done in frac_steps:
            save_ckpt(ckpt_dir / f"ckpt_step{done:07d}.pt", model, opt, scaler, done, loader, cfg,
                      {"fraction": frac_steps[done], "tokens_seen": done * tokens_per_step})
        if stop_at is not None and done >= stop_at:
            save_ckpt(latest, model, opt, scaler, done, loader, cfg)
            break

    logger.close()
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    train(load_train_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config), args.resume)


if __name__ == "__main__":
    main()
