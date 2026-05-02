"""End-to-end Medical Vision-Language Model assembly."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .vision_encoder import VisionEncoder, VisionEncoderConfig
from .text_decoder import TextDecoder, TextDecoderConfig
from .projector import CrossModalProjector, ProjectorConfig


@dataclass
class MedicalVLMConfig:
    vision: VisionEncoderConfig
    text: TextDecoderConfig
    projector_hidden_dim: int = 2048


class MedicalVLM(nn.Module):
    """Composite VLM: vision encoder + projector + autoregressive decoder.

    Forward pass concatenates projected visual tokens with text embeddings and
    feeds the joint sequence into the language decoder.
    """

    IMAGE_PLACEHOLDER = "<image>"

    def __init__(self, config: MedicalVLMConfig):
        super().__init__()
        self.config = config
        self.vision = VisionEncoder(config.vision)
        self.decoder = TextDecoder(config.text)
        self.projector = CrossModalProjector(
            ProjectorConfig(
                in_dim=self.vision.hidden_size,
                out_dim=self.decoder.hidden_size,
                hidden_dim=config.projector_hidden_dim,
            )
        )

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def _embed_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.decoder.embedding_layer(input_ids)

    def _build_joint_embeddings(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        visual_tokens = self.vision(pixel_values)            # (B, Nv, Dv)
        projected = self.projector(visual_tokens)            # (B, Nv, Dt)
        text_emb = self._embed_text(input_ids)               # (B, Nt, Dt)
        return torch.cat([projected, text_emb], dim=1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        joint = self._build_joint_embeddings(pixel_values, input_ids)

        if attention_mask is not None:
            n_visual = joint.shape[1] - input_ids.shape[1]
            visual_mask = torch.ones(
                (input_ids.shape[0], n_visual),
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            attention_mask = torch.cat([visual_mask, attention_mask], dim=1)

        if labels is not None:
            n_visual = joint.shape[1] - input_ids.shape[1]
            pad = torch.full(
                (labels.shape[0], n_visual),
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device,
            )
            labels = torch.cat([pad, labels], dim=1)

        return self.decoder(
            inputs_embeds=joint,
            attention_mask=attention_mask,
            labels=labels,
        )

    @torch.no_grad()
    def generate_report(
        self,
        pixel_values: torch.Tensor,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 160,
        **gen_kwargs,
    ) -> torch.Tensor:
        joint = self._build_joint_embeddings(pixel_values, prompt_ids)
        return self.decoder.generate(
            inputs_embeds=joint,
            max_new_tokens=max_new_tokens,
            **gen_kwargs,
        )
