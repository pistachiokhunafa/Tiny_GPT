"""GPT model with a hook system for interpretability.

Hooks (all off by default, zero overhead when `model.hooks` is None):
  * store=True  -> cache["resid_pre.{l}"]  residual entering block l (l = n_layers is the final residual)
                   cache["pattern.{l}"]    attention patterns (B, H, T, T)
                   cache["head_out.{l}"]   per-head outputs written to the residual (B, T, H, d_model)
                   cache["z.{l}"]          per-head attention outputs before W_o (B, T, H, head_dim)
  * resid_fns[l]: callable(resid) -> resid, applied to the residual entering block l
                   (steering: add a vector; SAE splicing: replace with a reconstruction)
  * head_edits[l]: {head: replacement}, replacement is None (zero-ablate) or a tensor broadcastable
                   to (B, T, head_dim) (mean-ablate), applied to z before W_o.
"""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.layers import Block, RMSNorm, rope_tables, swiglu_hidden


@dataclasses.dataclass
class GPTConfig:
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ctx_len: int = 256
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    use_sdpa: bool = False
    hidden: int | None = None  # SwiGLU hidden size; default 8/3 * d_model rounded to 64
    # Looping (weight sharing across depth). n_layers counts block *applications*.
    # layer_map[l] = index of the unique block used at application l; None = no sharing.
    # e.g. [0, 1, 2, 1, 2, 3]: 4 unique blocks, middle pair looped twice, same FLOPs as 6 layers.
    layer_map: list[int] | None = None

    def __post_init__(self):
        if self.hidden is None:
            self.hidden = swiglu_hidden(self.d_model)
        if self.layer_map is None:
            self.layer_map = list(range(self.n_layers))
        self.layer_map = [int(i) for i in self.layer_map]
        assert len(self.layer_map) == self.n_layers, "layer_map needs one entry per application"
        assert sorted(set(self.layer_map)) == list(range(self.n_unique)), "layer_map must use blocks 0..k-1"

    @property
    def n_unique(self) -> int:
        return max(self.layer_map) + 1


class Hooks:
    def __init__(self, store: bool = False):
        self.store = store
        self.cache: dict[str, torch.Tensor] = {}
        self.resid_fns: dict[int, Callable[[torch.Tensor], torch.Tensor]] = {}
        self.head_edits: dict[int, dict[int, torch.Tensor | None]] = {}

    def edit_heads(self, layer: int, z: torch.Tensor) -> torch.Tensor:
        edits = self.head_edits.get(layer)
        if not edits:
            return z
        z = z.clone()
        for h, rep in edits.items():
            z[:, :, h, :] = 0.0 if rep is None else rep.to(z.dtype)
        return z


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            Block(cfg.d_model, cfg.n_heads, cfg.hidden, cfg.norm_eps, cfg.use_sdpa) for _ in range(cfg.n_unique)
        )
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.ctx_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.hooks: Hooks | None = None
        self._init_weights()

    def _init_weights(self):
        std = 0.02
        for name, p in self.named_parameters():
            if p.dim() == 2:
                s = std / (2 * self.cfg.n_layers) ** 0.5 if name.endswith(("wo.weight", "w2.weight")) else std
                nn.init.normal_(p, mean=0.0, std=s)

    def block_at(self, l: int) -> Block:
        """Block used at application (depth position) l. Hooks and caches are keyed by l, not by block."""
        return self.blocks[self.cfg.layer_map[l]]

    # output head is tied to the token embedding
    def logits_from_resid(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.norm_f(x), self.tok_emb.weight)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, start_layer: int = 0,
                resid: torch.Tensor | None = None):
        """Standard forward, or continue from residual `resid` entering block `start_layer`."""
        T = idx.shape[1] if resid is None else resid.shape[1]
        assert T <= self.cfg.ctx_len
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        h = self.hooks
        x = self.tok_emb(idx) if resid is None else resid
        for l in range(start_layer, self.cfg.n_layers):
            if h is not None:
                if l in h.resid_fns:
                    x = h.resid_fns[l](x)
                if h.store:
                    h.cache[f"resid_pre.{l}"] = x.detach()
            x = self.block_at(l)(x, cos, sin, h, l)
        if h is not None:
            if self.cfg.n_layers in h.resid_fns:
                x = h.resid_fns[self.cfg.n_layers](x)
            if h.store:
                h.cache[f"resid_pre.{self.cfg.n_layers}"] = x.detach()
        logits = self.logits_from_resid(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def resid_at(self, idx: torch.Tensor, layer: int) -> torch.Tensor:
        """Residual stream entering block `layer` (runs only blocks 0..layer-1). No hooks applied."""
        T = idx.shape[1]
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.tok_emb(idx)
        for l in range(layer):
            x = self.block_at(l)(x, cos, sin, None, l)
        return x

    @contextmanager
    def hooked(self, store: bool = False):
        old = self.hooks
        self.hooks = Hooks(store=store)
        try:
            yield self.hooks
        finally:
            self.hooks = old

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()  # tied with the output head, counted once
        return n
