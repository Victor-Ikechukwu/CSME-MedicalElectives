"""
Image-quality improvement for CXR.

Classical, deterministic, no-training methods that radiologists trust and
that run instantly on CPU:
  * CLAHE           - local contrast enhancement (adaptive histogram eq.)
  * denoise         - edge-preserving noise reduction (Non-Local Means)
  * unsharp_mask    - detail/edge sharpening
  * gamma           - brightness correction
  * enhance_pipeline - sensible default combining the above

A no-reference quality score (variance-of-Laplacian sharpness + RMS
contrast) is provided so the app can report "before vs after".
"""
from __future__ import annotations

import numpy as np


def _as_gray_u8(img: np.ndarray) -> np.ndarray:
    import cv2
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    import cv2
    g = _as_gray_u8(img)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return op.apply(g)


def denoise(img: np.ndarray, strength: float = 7.0) -> np.ndarray:
    import cv2
    g = _as_gray_u8(img)
    return cv2.fastNlMeansDenoising(g, None, h=strength,
                                    templateWindowSize=7, searchWindowSize=21)


def unsharp_mask(img: np.ndarray, sigma: float = 2.0, amount: float = 1.0) -> np.ndarray:
    import cv2
    g = _as_gray_u8(img).astype(np.float32)
    blur = cv2.GaussianBlur(g, (0, 0), sigma)
    sharp = cv2.addWeighted(g, 1 + amount, blur, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def gamma(img: np.ndarray, g: float = 1.0) -> np.ndarray:
    inv = 1.0 / max(g, 1e-3)
    lut = ((np.arange(256) / 255.0) ** inv * 255).astype(np.uint8)
    return lut[_as_gray_u8(img)]


def enhance_pipeline(
    img: np.ndarray,
    do_denoise: bool = True,
    do_clahe: bool = True,
    do_sharpen: bool = True,
    clip_limit: float = 2.0,
    denoise_strength: float = 7.0,
    sharpen_amount: float = 0.8,
) -> np.ndarray:
    """Default enhancement chain: denoise -> CLAHE -> unsharp."""
    out = _as_gray_u8(img)
    if do_denoise:
        out = denoise(out, strength=denoise_strength)
    if do_clahe:
        out = clahe(out, clip_limit=clip_limit)
    if do_sharpen:
        out = unsharp_mask(out, amount=sharpen_amount)
    return out


# --------------------------------------------------------------------------- #
# No-reference quality metrics
# --------------------------------------------------------------------------- #
def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper)."""
    import cv2
    g = _as_gray_u8(img)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def rms_contrast(img: np.ndarray) -> float:
    """Root-mean-square contrast (std of intensities), 0..~127."""
    g = _as_gray_u8(img).astype(np.float32)
    return float(g.std())


def quality_report(before: np.ndarray, after: np.ndarray) -> dict:
    sb, sa = sharpness(before), sharpness(after)
    cb, ca = rms_contrast(before), rms_contrast(after)
    return {
        "sharpness_before": round(sb, 2),
        "sharpness_after": round(sa, 2),
        "sharpness_gain_pct": round(100 * (sa - sb) / (sb + 1e-6), 1),
        "contrast_before": round(cb, 2),
        "contrast_after": round(ca, 2),
        "contrast_gain_pct": round(100 * (ca - cb) / (cb + 1e-6), 1),
    }
