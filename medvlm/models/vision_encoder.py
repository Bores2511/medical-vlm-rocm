"""Vision encoder wrapper around HuggingFace ViT / BiomedCLIP backbones."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoImageProcessor


@dataclass
class VisionEncoderConfig:
    model_name: str = "google/vit-base-patch16-224-in21k"
    freeze: bool = True
    output_hidden_states: bool = False
    select_layer: int = -2  # penultimate layer, following LLaVA convention


class VisionEncoder(nn.Module):
    """Wraps a HuggingFace vision backbone and exposes a unified token interface.

    The encoder returns a sequence of patch tokens of shape (B, N, D) that
    downstream projectors can map into language model embedding space.
    """

    def __init__(self, config: VisionEncoderConfig):
        super().__init__()
        self.config = config
        self.backbone = AutoModel.from_pretrained(config.model_name)
        self.processor = AutoImageProcessor.from_pretrained(config.model_name)
        self._hidden_size = self.backbone.config.hidden_size

        if config.freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden = outputs.hidden_states[self.config.select_layer]
        # drop CLS token; keep patch tokens only (LLaVA-style)
        return hidden[:, 1:, :]

    def preprocess(self, images) -> torch.Tensor:
        batch = self.processor(images=images, return_tensors="pt")
        return batch["pixel_values"]
