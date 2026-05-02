"""Autoregressive text decoder with optional LoRA adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class TextDecoderConfig:
    model_name: str = "microsoft/biogpt"
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )
    gradient_checkpointing: bool = True


class TextDecoder(nn.Module):
    """Causal language model wrapper. Optionally injects LoRA adapters via PEFT."""

    def __init__(self, config: TextDecoderConfig):
        super().__init__()
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(config.model_name)
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        if config.use_lora:
            self._apply_lora()

    def _apply_lora(self) -> None:
        try:
            from peft import LoraConfig, get_peft_model, TaskType
        except ImportError as e:
            raise ImportError(
                "peft is required for LoRA support. Install with `pip install peft`."
            ) from e

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.lora_target_modules,
            bias="none",
        )
        self.model = get_peft_model(self.model, lora_cfg)

    @property
    def hidden_size(self) -> int:
        return self.model.config.hidden_size

    @property
    def embedding_layer(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        return self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )

    @torch.no_grad()
    def generate(self, inputs_embeds: torch.Tensor, **gen_kwargs) -> torch.Tensor:
        return self.model.generate(inputs_embeds=inputs_embeds, **gen_kwargs)
