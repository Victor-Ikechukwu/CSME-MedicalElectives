"""
Central configuration for the Pneumonia CXR pipeline.

Everything that a user might reasonably want to change (paths, model
backbones, thresholds) lives here so the rest of the code stays clean.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CXR_DATA_DIR", ROOT / "data"))
WEIGHTS_DIR = Path(os.environ.get("CXR_WEIGHTS_DIR", ROOT / "weights"))
OUTPUT_DIR = Path(os.environ.get("CXR_OUTPUT_DIR", ROOT / "outputs"))

for _p in (WEIGHTS_DIR, OUTPUT_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# RSNA Pneumonia Detection Challenge layout (Kaggle).
# Download with:  kaggle competitions download -c rsna-pneumonia-detection-challenge
RSNA = {
    "train_images": DATA_DIR / "stage_2_train_images",   # DICOM files
    "test_images": DATA_DIR / "stage_2_test_images",
    "labels_csv": DATA_DIR / "stage_2_train_labels.csv",  # patientId,x,y,width,height,Target
    "class_csv": DATA_DIR / "stage_2_detailed_class_info.csv",
}

# Optional lung-mask dataset for segmentation training
# (Montgomery / Shenzhen / JSRT converted to PNG masks).
LUNG_SEG = {
    "images": DATA_DIR / "lung_seg" / "images",
    "masks": DATA_DIR / "lung_seg" / "masks",
}

# --------------------------------------------------------------------------- #
# Image settings
# --------------------------------------------------------------------------- #
IMG_SIZE = 512                 # square resize for training/inference
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --------------------------------------------------------------------------- #
# Model configs
# --------------------------------------------------------------------------- #
@dataclass
class ClassifierCfg:
    backbone: str = "densenet121"      # torchvision backbone
    num_classes: int = 2               # Normal vs Pneumonia
    class_names: tuple = ("Normal", "Pneumonia")
    weights_file: str = "classifier_densenet121.pt"
    decision_threshold: float = 0.5    # P(pneumonia) above -> positive


@dataclass
class DetectorCfg:
    backbone: str = "fasterrcnn_resnet50_fpn"
    num_classes: int = 2               # background + opacity
    score_threshold: float = 0.5
    nms_iou: float = 0.3
    weights_file: str = "detector_fasterrcnn.pt"


@dataclass
class SegmenterCfg:
    arch: str = "Unet"                 # segmentation_models_pytorch arch
    encoder: str = "resnet34"
    encoder_weights: str = "imagenet"
    num_classes: int = 1               # lung mask (binary)
    mask_threshold: float = 0.5
    weights_file: str = "segmenter_unet.pt"


@dataclass
class TrainCfg:
    epochs: int = 20
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-5
    val_split: float = 0.15
    num_workers: int = 4
    seed: int = 42


@dataclass
class Config:
    classifier: ClassifierCfg = field(default_factory=ClassifierCfg)
    detector: DetectorCfg = field(default_factory=DetectorCfg)
    segmenter: SegmenterCfg = field(default_factory=SegmenterCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    img_size: int = IMG_SIZE
    device: str = "cuda" if os.environ.get("FORCE_CPU") != "1" else "cpu"


CFG = Config()


def device():
    """Resolve the compute device at call time (torch may not be importable at import)."""
    try:
        import torch
        if torch.cuda.is_available() and os.environ.get("FORCE_CPU") != "1":
            return "cuda"
    except Exception:
        pass
    return "cpu"
