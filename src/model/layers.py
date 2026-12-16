"""Transformer building blocks, written from scratch: RMSNorm, RoPE, attention, SwiGLU, Block.

Hook points (used by Phases 4-6) are driven by a `Hooks` object owned by the GPT model and
passed down to every block; see `src/model/gpt.py`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * g, computed in fp32 and cast back."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope_tables(head_dim: int, max_len: int, base: float = 10000.0):
    """cos/sin tables of shape (max_len, head_dim // 2)."""
    assert head_dim % 2 == 0
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float64)
    ang = torch.outer(pos, inv_freq)
    return ang.cos().float(), ang.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x[..., i], x[..., i + d/2]) by position-dependent angles (half-split layout).

    x: (B, H, T, D); cos/sin: (T, D/2), already indexed by position.
    """
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2].float(), x[..., d2:].float()
    c, s = cos[None, None], sin[None, None]
    out = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_sdpa: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_sdpa = use_sdpa
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, hooks=None, layer: int = 0):
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.wq(x).view(B, T, H, D).transpose(1, 2)
        k = self.wk(x).view(B, T, H, D).transpose(1, 2)
        v = self.wv(x).view(B, T, H, D).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        need_pattern = hooks is not None and hooks.store
        if self.use_sdpa and not need_pattern:
            z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(D)
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~mask, float("-inf"))
            att = scores.softmax(dim=-1)
            if need_pattern:
                hooks.cache[f"pattern.{layer}"] = att.detach()          # (B, H, T, T)
            z = (att @ v.float()).to(v.dtype)
        z = z.transpose(1, 2)                                          # (B, T, H, D)

        if hooks is not None:
            z = hooks.edit_heads(layer, z)
            if hooks.store:
                # per-head contribution to the residual stream: z_h @ W_o[:, h]^T -> (B, T, H, C)
                wo = self.wo.weight.view(C, H, D)
                hooks.cache[f"head_out.{layer}"] = torch.einsum("bthd,chd->bthc", z.float(), wo.float()).detach()
                hooks.cache[f"z.{layer}"] = z.detach()
        return self.wo(z.reshape(B, T, C))


def swiglu_hidden(d_model: int) -> int:
    """8/3 * d_model rounded to the nearest multiple of 64."""
    return int(round(8 * d_model / 3 / 64)) * 64


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, hidden: int, eps: float, use_sdpa: bool):
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps)
        self.attn = Attention(d_model, n_heads, use_sdpa)
        self.norm2 = RMSNorm(d_model, eps)
        self.mlp = SwiGLU(d_model, hidden)

    def forward(self, x, cos, sin, hooks=None, layer: int = 0):
        x = x + self.attn(self.norm1(x), cos, sin, hooks, layer)
        x = x + self.mlp(self.norm2(x))
        return x
