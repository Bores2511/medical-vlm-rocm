# Architecture

The system follows a three-stage compositional design.

## 1. Vision Encoder

- Default backbone: ViT-B/16 pretrained on ImageNet-21k
- Alternative: BiomedCLIP (Zhang et al., 2023)
- Output: (B, N_v, D_v) patch tokens; CLS dropped

## 2. Cross-Modal Projector

A two-layer MLP, in line with LLaVA-1.5:

    proj(x) = W_2 · GELU(W_1 · x)

Visual tokens are mapped from `D_v = 768` (ViT-B) to `D_t` (decoder hidden).

## 3. Autoregressive Decoder

Decoder receives `[V_proj ; E_text]` as `inputs_embeds`. Loss is masked over
projected-visual positions (target = -100) and computed over text positions only.

## Training Stages

| Stage | Vision | Projector | Decoder | Notes                                |
|------:|:------:|:---------:|:-------:|:-------------------------------------|
| I     | frozen | trainable | frozen  | Projector pretraining on MIMIC-CXR   |
| II    | frozen | trainable | LoRA    | Instruction-tuning for report style  |

This staging mirrors the LLaVA / MiniGPT-4 paradigm and is found to be more
stable than end-to-end joint training from random projector initialization.

## ROCm-specific Notes

- `flash-attention` ROCm port is enabled implicitly via `torch.nn.functional.scaled_dot_product_attention`
  when running on PyTorch ≥ 2.3 with HIP backend.
- bf16 autocast is preferred over fp16 on MI250/MI300 due to better dynamic range.
- `HSA_OVERRIDE_GFX_VERSION` may be required on consumer-class RDNA cards for
  development; not needed on Instinct hardware.
