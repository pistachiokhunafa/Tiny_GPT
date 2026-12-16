"""Sparse autoencoders, written from scratch: L1 (ReLU + L1 penalty) and TopK (+ AuxK, Gao et al. 2024).

x_hat = decode(encode(x)),  encode: pre = (x - b_dec) W_enc + b_enc,  decode: z W_dec + b_dec.
Rows of W_dec (one per latent) have unit norm: re-normalised after every optimizer step, and the gradient
component parallel to each row is removed before the step.
"""
from __future__ import annotations

import dataclasses

import torch
import torch.nn as nn


@dataclasses.dataclass
class SAEConfig:
    d_in: int = 384
    n_latents: int = 6144
    kind: str = "topk"          # "topk" | "l1" | "batchtopk"
    k: int = 32                 # topk / batchtopk
    l1_coeff: float = 1e-3      # l1: final lambda (warmed up linearly)
    aux_k: int = 256            # topk: latents used by the AuxK loss
    aux_coeff: float = 1 / 32   # topk: AuxK weight (Gao et al.)
    dead_tokens: int = 10_000_000  # a latent is "dead" if it has not fired for this many training tokens


class SAE(nn.Module):
    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg
        d, n = cfg.d_in, cfg.n_latents
        w = torch.randn(n, d)
        w = w / w.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(w)                       # (n, d), unit rows
        self.W_enc = nn.Parameter(w.t().clone())           # tied init (Gao et al.)
        self.b_enc = nn.Parameter(torch.zeros(n))
        self.b_dec = nn.Parameter(torch.zeros(d))
        # tokens since each latent last fired (training statistic, not a parameter)
        self.register_buffer("since_fired", torch.zeros(n, dtype=torch.long))
        self.register_buffer("batchtopk_threshold", torch.tensor(float("nan")))

    # ---------------------------------------------------------------- forward
    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.pre_acts(x)
        return self._activate(pre)

    def _activate(self, pre: torch.Tensor) -> torch.Tensor:
        kind = self.cfg.kind
        if kind == "l1":
            return torch.relu(pre)
        if kind == "topk":
            vals, idx = pre.topk(self.cfg.k, dim=-1)
            return torch.zeros_like(pre).scatter_(-1, idx, torch.relu(vals))
        if kind == "batchtopk":
            if self.training or torch.isnan(self.batchtopk_threshold):
                # keep the k * batch largest activations across the whole batch
                flat = torch.relu(pre).flatten()
                n_keep = min(self.cfg.k * pre.shape[0], flat.numel())
                vals, idx = flat.topk(n_keep)
                return torch.zeros_like(flat).scatter_(0, idx, vals).view_as(pre)
            return torch.where(pre > self.batchtopk_threshold, pre, torch.zeros_like(pre))
        raise ValueError(kind)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor):
        pre = self.pre_acts(x)
        z = self._activate(pre)
        return self.decode(z), z, pre

    # ---------------------------------------------------------------- loss
    def loss(self, x: torch.Tensor, l1_scale: float = 1.0) -> tuple[torch.Tensor, dict]:
        """Sum-of-squares MSE per token (averaged over the batch) + sparsity / auxiliary term."""
        x_hat, z, pre = self(x)
        err = x - x_hat
        mse = err.pow(2).sum(-1).mean()
        stats = {"mse": mse.detach()}
        total = mse
        if self.cfg.kind == "l1":
            l1 = (z * self.W_dec.norm(dim=1)).sum(-1).mean()
            total = total + self.cfg.l1_coeff * l1_scale * l1
            stats["l1"] = l1.detach()
        else:
            dead = self.since_fired >= self.cfg.dead_tokens
            if dead.any():
                # AuxK: reconstruct the residual error from the top aux_k dead latents
                k_aux = min(self.cfg.aux_k, int(dead.sum()))
                dead_pre = pre.masked_fill(~dead, float("-inf"))
                vals, idx = dead_pre.topk(k_aux, dim=-1)
                z_aux = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(vals))
                e_hat = z_aux @ self.W_dec
                aux = (err.detach() - e_hat).pow(2).sum(-1).mean() / err.detach().pow(2).sum(-1).mean().clamp_min(1e-8)
                total = total + self.cfg.aux_coeff * aux
                stats["aux"] = aux.detach()
        with torch.no_grad():
            fired = (z > 0).any(0)
            self.since_fired += x.shape[0]
            self.since_fired[fired] = 0
            stats["l0"] = (z > 0).float().sum(-1).mean()
            if self.cfg.kind == "batchtopk":
                # running estimate of the inference threshold: mean over batches of the smallest kept activation
                kept = z[z > 0]
                if kept.numel():
                    m = kept.min()
                    t = self.batchtopk_threshold
                    self.batchtopk_threshold.copy_(m if torch.isnan(t) else 0.99 * t + 0.01 * m)
        return total, stats

    # ---------------------------------------------------------------- decoder norm constraint
    @torch.no_grad()
    def remove_parallel_grad(self):
        if self.W_dec.grad is None:
            return
        w = self.W_dec
        self.W_dec.grad -= (self.W_dec.grad * w).sum(1, keepdim=True) * w

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))

    def dead_fraction(self) -> float:
        return float((self.since_fired >= self.cfg.dead_tokens).float().mean())
