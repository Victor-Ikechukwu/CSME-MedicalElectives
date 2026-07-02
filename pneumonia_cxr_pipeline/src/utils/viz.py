"""Visualization helpers: draw boxes, overlay masks, blend heatmaps."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def draw_boxes(
    rgb: np.ndarray,
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float] | None = None,
    color: Tuple[int, int, int] = (255, 60, 60),
    label: str = "opacity",
) -> np.ndarray:
    """Draw detection boxes (x1,y1,x2,y2) with optional scores on an RGB image."""
    import cv2

    out = rgb.copy()
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        txt = label
        if scores is not None:
            txt = f"{label} {scores[i]:.2f}"
        cv2.putText(out, txt, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out


def overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (60, 200, 90),
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend a binary mask (H, W) over an RGB image."""
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    for c in range(3):
        out[..., c][m] = (1 - alpha) * out[..., c][m] + alpha * color[c]
    return out.clip(0, 255).astype(np.uint8)


def blend_heatmap(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay a [0,1] CAM heatmap on an RGB image."""
    import cv2

    cam_u8 = np.uint8(255 * np.clip(cam, 0, 1))
    heat = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    out = (1 - alpha) * rgb.astype(np.float32) + alpha * heat.astype(np.float32)
    return out.clip(0, 255).astype(np.uint8)
