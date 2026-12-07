"""Consistent RGB preparation and illumination profiling for vegetation segmentation."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an image as EXIF-oriented uint8 RGB without per-image contrast stretching."""
    with Image.open(path) as image:
        image.load()
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8).copy()


def preprocess_rgb(
    rgb: np.ndarray,
    max_side_px: int | None = None,
    gray_world_white_balance: bool = False,
) -> np.ndarray:
    """Validate RGB, optionally white-balance, then resize without changing aspect ratio."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("Expected a non-empty HxWx3 RGB image")
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("RGB image must contain numeric values")
    if not np.isfinite(image).all():
        raise ValueError("RGB image must not contain NaN or infinity")
    if image.min() < 0 or image.max() > 255:
        raise ValueError("RGB values must be in the range 0..255")
    prepared: np.ndarray = image.astype(np.uint8, copy=True)
    if gray_world_white_balance:
        prepared = gray_world_balance(prepared)
    if max_side_px is not None and max(image.shape[:2]) > max_side_px:
        scale = max_side_px / max(image.shape[:2])
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        prepared = cv2.resize(prepared, size, interpolation=cv2.INTER_AREA)
    return prepared


def gray_world_balance(rgb: np.ndarray) -> np.ndarray:
    """Apply conservative gray-world gains while retaining the input brightness range."""
    image = np.asarray(rgb, dtype=np.float32)
    means = image.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    target = float(means.mean())
    if target <= 1e-6 or np.any(means <= 1e-6):
        return np.asarray(rgb, dtype=np.uint8).copy()
    gains = np.clip(target / means, 0.5, 2.0)
    return np.clip(image * gains[None, None, :], 0, 255).astype(np.uint8)


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a categorical mask using nearest-neighbour interpolation."""
    height, width = shape
    if mask.shape == shape:
        return mask.astype(np.uint8, copy=True)
    return cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)


def preprocess_pair(
    rgb: np.ndarray,
    mask: np.ndarray,
    max_side_px: int | None = None,
    gray_world_white_balance: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare an image/mask pair, keeping all categorical labels pixel-aligned."""
    if rgb.shape[:2] != mask.shape[:2]:
        raise ValueError(f"Image/mask dimensions differ: {rgb.shape[:2]} != {mask.shape[:2]}")
    prepared = preprocess_rgb(rgb, max_side_px, gray_world_white_balance)
    aligned_mask = resize_mask(mask, prepared.shape[:2])
    return prepared, aligned_mask


def compute_illumination_profile(rgb: np.ndarray) -> dict[str, Any]:
    """Summarize brightness, dynamic range, and low-light/shadow indicators."""
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    mean_v = float(val.mean())
    std_v = float(val.std())
    dark_fraction = float(np.mean(val < 0.16) * 100.0)
    glare_fraction = float(np.mean((val > 0.94) & (sat < 0.12)) * 100.0)
    return {
        "mean_brightness": round(mean_v, 3),
        "brightness_std": round(std_v, 3),
        "low_light_pct": round(dark_fraction, 1),
        "glare_pct": round(glare_fraction, 1),
        "is_low_light": mean_v < 0.22,
    }


__all__ = [
    "compute_illumination_profile",
    "gray_world_balance",
    "load_rgb_image",
    "preprocess_pair",
    "preprocess_rgb",
    "resize_mask",
]
