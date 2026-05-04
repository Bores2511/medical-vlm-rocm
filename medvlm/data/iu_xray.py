"""IU X-Ray (Open-i) dataset adapter."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Optional

from PIL import Image
from torch.utils.data import Dataset


class IUXRayDataset(Dataset):
    """Reads the Open-i IU X-Ray CSV split.

    Each row contains: image_file, indication, findings, impression.
    """

    def __init__(
        self,
        csv_path: str | Path,
        image_root: str | Path,
        transform: Optional[Callable] = None,
    ):
        self.csv_path = Path(csv_path)
        self.image_root = Path(image_root)
        self.transform = transform
        self.rows = self._load()

    def _load(self):
        rows = []
        with self.csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                rows.append(r)
        return rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img = Image.open(self.image_root / r["image_file"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return {
            "image": img,
            "text": r.get("impression", "").strip(),
            "indication": r.get("indication", "").strip(),
        }
