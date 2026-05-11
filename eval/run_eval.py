"""Evaluation entry point for medical-vlm-rocm.

Loads a checkpoint, runs greedy generation on the eval split, and computes
BLEU / ROUGE-L metrics. RadGraph-F1 is gated behind --radgraph because it
introduces heavy dependencies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import torch
import yaml
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm

from medvlm.models import MedicalVLM
from medvlm.models.vision_encoder import VisionEncoderConfig
from medvlm.models.text_decoder import TextDecoderConfig
from medvlm.models.vlm import MedicalVLMConfig
from medvlm.data import MIMICCXRDataset
from medvlm.utils import compute_text_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--output", type=str, default="eval_results.json")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--radgraph", action="store_true")
    return p.parse_args()


def load_model(cfg: dict, ckpt: str) -> MedicalVLM:
    vision_cfg = VisionEncoderConfig(**cfg["vision"])
    text_cfg = TextDecoderConfig(**cfg["text"])
    vlm_cfg = MedicalVLMConfig(vision=vision_cfg, text=text_cfg,
                               projector_hidden_dim=cfg.get("projector_hidden_dim", 2048))
    model = MedicalVLM(vlm_cfg)
    sd = torch.load(Path(ckpt) / "pytorch_model.bin", map_location="cpu")
    model.load_state_dict(sd, strict=False)
    return model


def main() -> None:
    args = parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(cfg, args.checkpoint).to(device)
    model.eval()

    tokenizer = model.decoder.tokenizer
    tx = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = MIMICCXRDataset(
        manifest_path=cfg[f"manifest_{args.split}"],
        image_root=cfg["image_root"],
        transform=tx,
        target=cfg.get("target", "impression"),
    )
    loader = DataLoader(ds, batch_size=cfg.get("eval_batch_size", 4),
                        shuffle=False, num_workers=2)

    prompt = "Describe the chest radiograph findings: "
    refs: List[str] = []
    hyps: List[str] = []

    with torch.no_grad():
        for batch in tqdm(loader):
            pixel_values = batch["image"].to(device)
            prompts = [prompt] * pixel_values.shape[0]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            out_ids = model.generate_report(
                pixel_values=pixel_values,
                prompt_ids=enc["input_ids"],
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
            decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            hyps.extend(decoded)
            refs.extend(batch["text"])

    metrics = compute_text_metrics(refs, hyps)

    if args.radgraph:
        from eval.radgraph_score import radgraph_f1
        metrics["radgraph_f1"] = radgraph_f1(refs, hyps)

    print(json.dumps(metrics, indent=2))
    Path(args.output).write_text(json.dumps(
        {"metrics": metrics, "n_examples": len(refs)}, indent=2
    ))


if __name__ == "__main__":
    main()
