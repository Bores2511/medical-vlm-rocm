"""MIMIC-CXR dataset adapter.

Expects the standard PhysioNet directory layout:

    mimic-cxr-jpg/
        files/p10/p10000032/s50414267/<dicom_id>.jpg
    mimic-cxr-reports/
        files/p10/p10000032/s50414267.txt
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class MIMICExample:
    image_path: Path
    findings: str
    impression: str
    subject_id: str
    study_id: str


class MIMICCXRDataset(Dataset):
    """Reads a manifest .jsonl produced by `scripts/build_mimic_manifest.py`."""

    def __init__(
        self,
        manifest_path: str | Path,
        image_root: str | Path,
        transform: Optional[Callable] = None,
        target: str = "impression",  # "impression" | "findings" | "joint"
    ):
        self.manifest_path = Path(manifest_path)
        self.image_root = Path(image_root)
        self.transform = transform
        self.target = target
        self.examples: List[MIMICExample] = self._load()

    def _load(self) -> List[MIMICExample]:
        rows: List[MIMICExample] = []
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                rows.append(
                    MIMICExample(
                        image_path=self.image_root / rec["image_path"],
                        findings=rec.get("findings", "").strip(),
                        impression=rec.get("impression", "").strip(),
                        subject_id=str(rec["subject_id"]),
                        study_id=str(rec["study_id"]),
                    )
                )
        return rows

    def _target_text(self, ex: MIMICExample) -> str:
        if self.target == "impression":
            return ex.impression
        if self.target == "findings":
            return ex.findings
        return f"FINDINGS: {ex.findings}\nIMPRESSION: {ex.impression}"

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]
        image = Image.open(ex.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "text": self._target_text(ex),
            "study_id": ex.study_id,
        }
