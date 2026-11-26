"""Convolutional query network for FiLM modulation."""

from __future__ import annotations

import torch
from torch import nn


class ConvFilmQueryNet(nn.Module):
    """Reduce an image to a FiLM query vector with a two-layer conv stem."""

    def __init__(
        self,
        in_channels: int = 3,
        stem_channels: tuple[int, int] = (8, 16),
        kernel_sizes: tuple[int, int] = (16, 16),
        strides: tuple[int, int] = (2, 2),
        hidden_dim: int = 64,
        query_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(stem_channels) != 2 or len(kernel_sizes) != 2 or len(strides) != 2:
            raise ValueError("FiLM conv stem expects exactly two layers")

        layers: list[nn.Module] = []
        channels = in_channels
        for out_channels, kernel_size, stride in zip(stem_channels, kernel_sizes, strides):
            layers.extend(
                [
                    nn.Conv2d(channels, out_channels, kernel_size=kernel_size, stride=stride),
                    nn.GELU(),
                ]
            )
            channels = out_channels
        self.conv = nn.Sequential(*layers)
        self.query_dim = query_dim
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(stem_channels[-1]),
            nn.Linear(stem_channels[-1], hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.net(self.conv(pixel_values))
