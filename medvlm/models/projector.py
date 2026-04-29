"""Cross-modal projection from vision token space to language token space."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ProjectorConfig:
    in_dim: int
    out_dim: int
    hidden_dim: int = 2048
    dropout: float = 0.0
    activation: str = "gelu"


class CrossModalProjector(nn.Module):
    """Two-layer MLP projector following the LLaVA-1.5 design."""

    def __init__(self, config: ProjectorConfig):
        super().__init__()
        act = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}[config.activation]
        self.net = nn.Sequential(
            nn.Linear(config.in_dim, config.hidden_dim),
            act(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.out_dim),
        )

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        return self.net(visual_tokens)
