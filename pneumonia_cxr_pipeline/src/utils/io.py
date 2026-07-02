"""Image I/O helpers: read DICOM or standard formats into a normalized array."""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np


def read_dicom(path: Union[str, Path]) -> np.ndarray:
    """Read a DICOM file into an 8-bit grayscale numpy array (H, W)."""
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut

    ds = pydicom.dcmread(str(path))
    arr = apply_voi_lut(ds.pixel_array, ds)

    # MONOCHROME1 means higher value == darker; invert so bone is bright.
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = np.amax(arr) - arr

    arr = arr.astype(np.float32)
    arr -= arr.min()
    if arr.max() > 0:
        arr /= arr.max()
    return (arr * 255).astype(np.uint8)


def read_image(path: Union[str, Path]) -> np.ndarray:
    """Read any supported image (DICOM/PNG/JPG) as 8-bit grayscale (H, W)."""
    path = Path(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        return read_dicom(path)

    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def to_rgb(gray: np.ndarray) -> np.ndarray:
    """Stack a grayscale image into 3 channels (H, W, 3)."""
    if gray.ndim == 3:
        return gray
    return np.stack([gray] * 3, axis=-1)
