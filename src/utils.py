"""Shared helpers: seeding, AMP settings, config loading, run metadata."""
from __future__ import annotations

import dataclasses
import random
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclasses.dataclass
class AmpSettings:
    dtype: torch.dtype          # autocast dtype (float32 means autocast off)
    use_scaler: bool            # GradScaler needed (fp16 only)
    device_type: str

    def autocast(self):
        if self.dtype == torch.float32:
            return nullcontext()
        return torch.autocast(device_type=self.device_type, dtype=self.dtype)


def get_amp_settings(device: str | torch.device | None = None) -> AmpSettings:
    """CLAUDE.md 1.4: bf16 without scaler on capability >= 8.0, fp16 + GradScaler below; fp32 off-GPU."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        return AmpSettings(torch.float32, False, device.type)
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) >= (8, 0):
        return AmpSettings(torch.bfloat16, False, "cuda")
    return AmpSettings(torch.float16, True, "cuda")


def load_config(path: str | Path, cls):
    """Load a YAML file into dataclass `cls`; unknown keys are an error."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
    return cls(**raw)


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"
