"""Predictor for I-JEPA latent prediction."""

from __future__ import annotations

import torch
from torch import nn


class IJEPAEncoderPredictor(nn.Module):
    """Predict target patch latents from context latents and mask tokens."""

    def __init__(
        self,
        embed_dim: int = 1280,
        predictor_embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=predictor_embed_dim,
            nhead=num_heads,
            dim_feedforward=int(predictor_embed_dim * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_pos: torch.Tensor,
        target_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target latents.

        :param context_tokens: [B, Nc, D].
        :param context_pos: [B, Nc, D].
        :param target_pos: [B, Nt, D].
        :return: Predicted target latents [B, Nt, D].
        """
        x = self.predictor_embed(context_tokens) + self.predictor_embed(context_pos)
        b, nt, _ = target_pos.shape
        pred_tokens = self.mask_token.expand(b, nt, -1) + self.predictor_embed(target_pos)
        x = torch.cat([x, pred_tokens], dim=1)
        x = self.predictor(x)
        x = self.predictor_norm(x)
        pred = self.predictor_proj(x[:, -nt:])
        return pred
