"""Linear warm-up then cosine decay to a floor."""
from __future__ import annotations

import math


def lr_at(step: int, peak: float, warmup: int, total: int, min_frac: float = 0.1) -> float:
    """step is 0-based. Warm-up: peak * (step + 1) / warmup, so step warmup-1 reaches peak.
    Then cosine from peak (at step = warmup) down to min_frac * peak (at step = total)."""
    floor = min_frac * peak
    if step < warmup:
        return peak * (step + 1) / warmup
    if step >= total:
        return floor
    progress = (step - warmup) / max(1, total - warmup)
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))
