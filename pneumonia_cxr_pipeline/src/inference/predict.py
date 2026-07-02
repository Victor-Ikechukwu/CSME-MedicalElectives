"""
Unified inference API used by the Streamlit app and CLI.

`CXRPredictor` lazily loads whichever models have weights available.
If a weights file is missing, that head runs in DEMO mode:
  * classifier -> ImageNet-pretrained backbone with random head (flagged demo)
  * detector   -> COCO-pretrained Faster R-CNN (flagged demo)
  * segmenter  -> ImageNet-encoder U-Net with random decoder (flagged demo)
so the whole app is runnable before you train anything, while clearly
labelling outputs as not-clinically-valid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from config import CFG, WEIGHTS_DIR, IMAGENET_MEAN, IMAGENET_STD, device
from src.utils.io import read_image, to_rgb


@dataclass
class ClassificationResult:
    label: str
    prob_pneumonia: float
    probs: Dict[str, float]
    demo: bool = False
    cam: Optional[np.ndarray] = None


@dataclass
class DetectionResult:
    boxes: List[List[float]]
    scores: List[float]
    demo: bool = False


@dataclass
class SegmentationResult:
    mask: np.ndarray          # binary HxW at original resolution
    lung_area_frac: float
    demo: bool = False


def _preprocess(rgb: np.ndarray, size: int):
    import torch
    import cv2

    img = cv2.resize(rgb, (size, size)).astype(np.float32) / 255.0
    img = (img - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    tensor = torch.as_tensor(img.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    return tensor


class CXRPredictor:
    def __init__(self, cfg=CFG, weights_dir: Path = WEIGHTS_DIR):
        self.cfg = cfg
        self.weights_dir = Path(weights_dir)
        self.device = device()
        self._clf = self._det = self._seg = None
        self._clf_demo = self._det_demo = self._seg_demo = True

    # ------------------------------------------------------------------ #
    # lazy model loaders
    # ------------------------------------------------------------------ #
    def _load_state(self, model, filename):
        import torch
        path = self.weights_dir / filename
        if path.exists():
            state = torch.load(path, map_location=self.device)
            state = state.get("model", state) if isinstance(state, dict) else state
            model.load_state_dict(state)
            return True
        return False

    @property
    def clf(self):
        if self._clf is None:
            from src.models.classifier import build_classifier
            m = build_classifier(self.cfg.classifier, pretrained=True)
            self._clf_demo = not self._load_state(m, self.cfg.classifier.weights_file)
            self._clf = m.to(self.device).eval()
        return self._clf

    @property
    def det(self):
        if self._det is None:
            from src.models.detector import build_detector
            has = (self.weights_dir / self.cfg.detector.weights_file).exists()
            # pretrained COCO weights give a usable demo when no trained file exists
            m = build_detector(self.cfg.detector, pretrained=not has)
            self._det_demo = not (has and self._load_state(m, self.cfg.detector.weights_file))
            self._det = m.to(self.device).eval()
        return self._det

    @property
    def seg(self):
        if self._seg is None:
            from src.models.segmenter import build_segmenter
            m = build_segmenter(self.cfg.segmenter)
            self._seg_demo = not self._load_state(m, self.cfg.segmenter.weights_file)
            self._seg = m.to(self.device).eval()
        return self._seg

    # ------------------------------------------------------------------ #
    # public inference methods
    # ------------------------------------------------------------------ #
    def classify(self, rgb: np.ndarray, with_cam: bool = True) -> ClassificationResult:
        import torch
        x = _preprocess(rgb, self.cfg.img_size).to(self.device)
        with torch.no_grad():
            logits = self.clf(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        names = self.cfg.classifier.class_names
        p_pneu = float(probs[names.index("Pneumonia")])
        label = "Pneumonia" if p_pneu >= self.cfg.classifier.decision_threshold else "Normal"

        cam = None
        if with_cam and not self._clf_demo:
            try:
                from src.inference.gradcam import compute_gradcam
                from src.models.classifier import target_layer_for_gradcam
                tl = target_layer_for_gradcam(self.clf, self.cfg.classifier)
                cam = compute_gradcam(self.clf, x, tl,
                                      target_category=names.index("Pneumonia"))
            except Exception:
                cam = None

        return ClassificationResult(
            label=label, prob_pneumonia=p_pneu,
            probs={n: float(probs[i]) for i, n in enumerate(names)},
            demo=self._clf_demo, cam=cam,
        )

    def detect(self, rgb: np.ndarray) -> DetectionResult:
        import torch
        h, w = rgb.shape[:2]
        size = self.cfg.img_size
        x = _preprocess(rgb, size).to(self.device)
        with torch.no_grad():
            out = self.det(x)[0]
        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        keep = scores >= self.cfg.detector.score_threshold
        boxes, scores = boxes[keep], scores[keep]
        # rescale boxes from model size back to original resolution
        sx, sy = w / size, h / size
        boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]
        return DetectionResult(boxes=boxes, scores=[float(s) for s in scores],
                               demo=self._det_demo)

    def segment(self, rgb: np.ndarray) -> SegmentationResult:
        import torch
        import cv2
        h, w = rgb.shape[:2]
        size = self.cfg.img_size
        x = _preprocess(rgb, size).to(self.device)
        with torch.no_grad():
            logits = self.seg(x)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        mask_small = (prob >= self.cfg.segmenter.mask_threshold).astype(np.uint8)
        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
        frac = float(mask.mean())
        return SegmentationResult(mask=mask, lung_area_frac=frac, demo=self._seg_demo)

    # convenience: run everything on a file path
    def run_all(self, image_path) -> dict:
        rgb = to_rgb(read_image(image_path))
        return {
            "classification": self.classify(rgb),
            "detection": self.detect(rgb),
            "segmentation": self.segment(rgb),
        }
