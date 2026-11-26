"""FiLM conditioning modules adapted for classifier LayerNorm outputs."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class BaseFiLM(nn.Module):
    @staticmethod
    def _init_film(weight: torch.Tensor, bias: torch.Tensor, d_model: int) -> None:
        nn.init.normal_(weight, mean=0.0, std=1e-3)
        bias[..., :d_model].fill_(1.0)
        bias[..., d_model:].zero_()

    @staticmethod
    def _squash(x: torch.Tensor, limit: float = 5.0) -> torch.Tensor:
        return (limit * torch.arcsinh(x / limit)).clamp(-limit * 2, limit * 2)


class FilmLN(BaseFiLM):
    """Shared-query FiLM producing per-block gamma/beta for LayerNorm outputs."""

    def __init__(
        self,
        query_dim: int,
        d_model: int,
        num_layers: int,
        head_rank: int = 2,
        dropout: float = 0.0,
        gate_init: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.bottleneck = max(32, query_dim // 4)
        self.compress = nn.Sequential(
            nn.Linear(query_dim, self.bottleneck),
            nn.LayerNorm(self.bottleneck),
            nn.Dropout(dropout),
        )
        self.head_in_weight = nn.Parameter(torch.empty(num_layers, self.bottleneck, head_rank))
        self.head_in_bias = nn.Parameter(torch.empty(num_layers, head_rank))
        self.head_ln_weight = nn.Parameter(torch.ones(num_layers, head_rank))
        self.head_ln_bias = nn.Parameter(torch.zeros(num_layers, head_rank))
        self.head_out_weight = nn.Parameter(torch.empty(num_layers, head_rank, 2 * d_model))
        self.head_out_bias = nn.Parameter(torch.empty(num_layers, 2 * d_model))
        self.gate = nn.Parameter(torch.zeros(num_layers))
        self.dropout_p = dropout
        self.ln_eps = 1e-5
        self._reset_parameters(gate_init)

    def _reset_parameters(self, gate_init: float) -> None:
        with torch.no_grad():
            bound = 1.0 / math.sqrt(self.bottleneck)
            for i in range(self.num_layers):
                nn.init.kaiming_uniform_(self.head_in_weight[i], a=math.sqrt(5))
                nn.init.uniform_(self.head_in_bias[i], -bound, bound)
            self.head_ln_weight.fill_(1.0)
            self.head_ln_bias.zero_()
            self._init_film(self.head_out_weight, self.head_out_bias, self.d_model)
            self.gate.copy_(torch.linspace(gate_init, -gate_init, self.num_layers))

    def forward(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.compress(query)
        x = torch.einsum("bd,ldr->lbr", h, self.head_in_weight) + self.head_in_bias.unsqueeze(1)
        x32 = x.float()
        x32 = (x32 - x32.mean(dim=-1, keepdim=True)) * torch.rsqrt(
            x32.var(dim=-1, unbiased=False, keepdim=True) + self.ln_eps
        )
        x32 = x32 * self.head_ln_weight.float().unsqueeze(1) + self.head_ln_bias.float().unsqueeze(
            1
        )
        x = x32.to(h.dtype)
        if self.dropout_p > 0:
            x = F.dropout(x, p=self.dropout_p, training=self.training)
        w = torch.einsum("lbr,lrd->lbd", x, self.head_out_weight) + self.head_out_bias.unsqueeze(1)
        w = self._squash(w)
        gamma, beta = w.chunk(2, dim=-1)
        gate = torch.sigmoid(self.gate).to(gamma.dtype).view(-1, 1, 1)
        gamma = 1.0 + gate * (gamma - 1.0)
        beta = gate * beta
        return gamma, beta
