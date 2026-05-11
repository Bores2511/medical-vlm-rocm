"""Stage-1 training: projector pretraining (frozen vision + frozen decoder).

Run with:
    accelerate launch train/train_vlm.py --config configs/mi250_base.yaml
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

from medvlm.models import MedicalVLM
from medvlm.models.vision_encoder import VisionEncoderConfig
from medvlm.models.text_decoder import TextDecoderConfig
from medvlm.models.vlm import MedicalVLMConfig
from medvlm.data import MIMICCXRDataset
from medvlm.utils import describe_rocm_env


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train medical-vlm-rocm")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--output-dir", type=str, default="outputs")
    p.add_argument("--resume", type=str, default=None)
    return p.parse_args()


def build_model(cfg: dict) -> MedicalVLM:
    vision_cfg = VisionEncoderConfig(**cfg["vision"])
    text_cfg = TextDecoderConfig(**cfg["text"])
    vlm_cfg = MedicalVLMConfig(
        vision=vision_cfg,
        text=text_cfg,
        projector_hidden_dim=cfg.get("projector_hidden_dim", 2048),
    )
    return MedicalVLM(vlm_cfg)


def build_dataloader(cfg: dict, tokenizer) -> DataLoader:
    tx = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    ds = MIMICCXRDataset(
        manifest_path=cfg["manifest_path"],
        image_root=cfg["image_root"],
        transform=tx,
        target=cfg.get("target", "impression"),
    )

    def collate(batch):
        images = torch.stack([b["image"] for b in batch], dim=0)
        texts = [b["text"] for b in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=cfg.get("max_length", 256),
            return_tensors="pt",
        )
        labels = enc["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100
        return {
            "pixel_values": images,
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }

    return DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collate,
        pin_memory=True,
    )


def main() -> None:
    args = parse_args()
    with open(args.config, "r") as fh:
        cfg = yaml.safe_load(fh)

    set_seed(cfg.get("seed", 1337))
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.get("grad_accum", 1),
        mixed_precision=cfg.get("mixed_precision", "bf16"),
        log_with=None,
    )

    if accelerator.is_main_process:
        print("[env]", describe_rocm_env())

    model = build_model(cfg)
    loader = build_dataloader(cfg, model.decoder.tokenizer)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(cfg["lr"]),
        weight_decay=cfg.get("weight_decay", 0.01),
    )

    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for epoch in range(cfg["epochs"]):
        model.train()
        progress = tqdm(loader, disable=not accelerator.is_local_main_process)
        for batch in progress:
            with accelerator.accumulate(model):
                out = model(**batch)
                loss = out.loss
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

            global_step += 1
            if accelerator.is_local_main_process:
                progress.set_description(
                    f"epoch={epoch} step={global_step} loss={loss.item():.4f}"
                )

        if accelerator.is_main_process:
            ckpt = output_dir / f"epoch-{epoch}"
            ckpt.mkdir(parents=True, exist_ok=True)
            accelerator.save_state(str(ckpt))


if __name__ == "__main__":
    main()
