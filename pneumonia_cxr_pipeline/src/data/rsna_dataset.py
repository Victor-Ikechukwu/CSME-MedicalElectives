"""
RSNA Pneumonia Detection Challenge dataset wrappers.

The RSNA labels CSV has one row per bounding box:
    patientId, x, y, width, height, Target
Rows with Target==0 are negatives (x/y/width/height are NaN).
A patient may appear on multiple rows (multiple opacities).

We expose three Dataset views over the same source:
  * RSNAClassification  -> (image, label)         Normal(0) / Pneumonia(1)
  * RSNADetection       -> (image, target_dict)   torchvision detection format
  * LungSegmentation    -> (image, mask)           binary lung mask (separate data)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from src.utils.io import read_image, to_rgb


def _load_labels(labels_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    expected = {"patientId", "Target"}
    if not expected.issubset(df.columns):
        raise ValueError(f"{labels_csv} missing columns {expected - set(df.columns)}")
    return df


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
class RSNAClassification(Dataset):
    def __init__(self, images_dir, labels_csv, transform: Optional[Callable] = None):
        self.images_dir = Path(images_dir)
        self.transform = transform
        df = _load_labels(Path(labels_csv))
        # one label per patient: positive if any row has Target==1
        agg = df.groupby("patientId")["Target"].max().reset_index()
        self.samples: List[Tuple[str, int]] = list(
            zip(agg["patientId"], agg["Target"].astype(int))
        )

    def __len__(self):
        return len(self.samples)

    def _path(self, pid: str) -> Path:
        p = self.images_dir / f"{pid}.dcm"
        return p if p.exists() else self.images_dir / f"{pid}.png"

    def __getitem__(self, idx):
        pid, label = self.samples[idx]
        img = to_rgb(read_image(self._path(pid)))
        if self.transform:
            img = self.transform(image=img)["image"]
        return img, label


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
class RSNADetection(Dataset):
    """Positive patients only (they have boxes). Torchvision detection format."""

    def __init__(self, images_dir, labels_csv, transform: Optional[Callable] = None,
                 positives_only: bool = True):
        import torch  # local import so module is importable without torch

        self.torch = torch
        self.images_dir = Path(images_dir)
        self.transform = transform
        df = _load_labels(Path(labels_csv))
        if positives_only:
            df = df[df["Target"] == 1]

        self.boxes_by_pid: Dict[str, List[List[float]]] = {}
        for _, r in df.iterrows():
            if np.isnan(r.get("x", np.nan)):
                continue
            x, y, w, h = r["x"], r["y"], r["width"], r["height"]
            self.boxes_by_pid.setdefault(r["patientId"], []).append(
                [float(x), float(y), float(x + w), float(y + h)]
            )
        self.pids = list(self.boxes_by_pid.keys())

    def __len__(self):
        return len(self.pids)

    def _path(self, pid: str) -> Path:
        p = self.images_dir / f"{pid}.dcm"
        return p if p.exists() else self.images_dir / f"{pid}.png"

    def __getitem__(self, idx):
        pid = self.pids[idx]
        img = to_rgb(read_image(self._path(pid)))
        boxes = self.boxes_by_pid[pid]
        labels = [1] * len(boxes)  # single foreground class "opacity"

        if self.transform:
            out = self.transform(image=img, bboxes=boxes, labels=labels)
            img = out["image"]
            boxes = out["bboxes"]
            labels = out["labels"]

        target = {
            "boxes": self.torch.as_tensor(boxes, dtype=self.torch.float32).reshape(-1, 4),
            "labels": self.torch.as_tensor(labels, dtype=self.torch.int64),
            "image_id": self.torch.tensor([idx]),
        }
        return img, target


def detection_collate(batch):
    """Detection needs variable-length targets -> keep as tuples."""
    return tuple(zip(*batch))


# --------------------------------------------------------------------------- #
# Segmentation (lung masks - separate dataset such as Montgomery/Shenzhen)
# --------------------------------------------------------------------------- #
class LungSegmentation(Dataset):
    def __init__(self, images_dir, masks_dir, transform: Optional[Callable] = None):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transform = transform
        exts = {".png", ".jpg", ".jpeg", ".dcm"}
        self.image_files = sorted(
            [p for p in self.images_dir.glob("*") if p.suffix.lower() in exts]
        )

    def __len__(self):
        return len(self.image_files)

    def _mask_path(self, img_path: Path) -> Path:
        for ext in (".png", ".jpg", ".jpeg"):
            cand = self.masks_dir / f"{img_path.stem}{ext}"
            if cand.exists():
                return cand
        return self.masks_dir / f"{img_path.stem}.png"

    def __getitem__(self, idx):
        import torch

        img_path = self.image_files[idx]
        img = to_rgb(read_image(img_path))
        mask = read_image(self._mask_path(img_path))
        mask = (mask > 127).astype(np.float32)

        if self.transform:
            out = self.transform(image=img, mask=mask)
            img = out["image"]
            mask = out["mask"]
        mask = torch.as_tensor(np.asarray(mask), dtype=torch.float32).unsqueeze(0)
        return img, mask
