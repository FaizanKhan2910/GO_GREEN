"""Stable RGB vegetation features shared by model training and inference."""

from collections.abc import Iterator

import cv2
import numpy as np

FEATURE_NAMES = (
    "red", "green", "blue", "chromatic_r", "chromatic_g", "chromatic_b",
    "exg", "gli", "vari", "hue", "saturation", "value",
    "lab_l", "lab_a", "lab_b", "gray_local_std_5x5", "exg_local_std_5x5",
)


def extract_feature_tile(rgb: np.ndarray) -> np.ndarray:
    """Return H×W×F float32 features in ``FEATURE_NAMES`` order."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB image must have shape (height, width, 3)")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("RGB image must contain finite numeric values")
    if image.min(initial=0) < 0 or image.max(initial=0) > 255:
        raise ValueError("RGB values must be in the range [0, 255]")

    rgb_f = image.astype(np.float32, copy=False) / 255.0
    r, g, b = cv2.split(rgb_f)
    total = r + g + b
    safe_total = np.maximum(total, 1e-6)
    chromatic = (r / safe_total, g / safe_total, b / safe_total)
    exg = 2.0 * g - r - b
    gli_denominator = 2.0 * g + r + b
    gli = np.divide(2.0 * g - r - b, gli_denominator,
                    out=np.zeros_like(g), where=np.abs(gli_denominator) > 1e-6)
    vari_denominator = g + r - b
    vari = np.divide(g - r, vari_denominator, out=np.zeros_like(g),
                     where=np.abs(vari_denominator) > 1e-6)
    hsv = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2GRAY)
    gray_mean, gray_sq_mean = _local_moments(gray)
    exg_mean, exg_sq_mean = _local_moments(exg)
    gray_std = np.sqrt(np.maximum(gray_sq_mean - gray_mean * gray_mean, 0.0))
    exg_std = np.sqrt(np.maximum(exg_sq_mean - exg_mean * exg_mean, 0.0))

    return np.stack((
        r, g, b, *chromatic, exg, gli, vari,
        hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2],
        lab[:, :, 0] / 100.0,
        lab[:, :, 1] / 128.0,
        lab[:, :, 2] / 128.0,
        gray_std, exg_std,
    ), axis=-1).astype(np.float32, copy=False)


def _local_moments(channel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = cv2.boxFilter(channel, cv2.CV_32F, (5, 5), normalize=True,
                         borderType=cv2.BORDER_REFLECT_101)
    squared = cv2.boxFilter(channel * channel, cv2.CV_32F, (5, 5), normalize=True,
                            borderType=cv2.BORDER_REFLECT_101)
    return mean, squared


def iter_feature_tiles(rgb: np.ndarray, tile_rows: int = 256) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield ``(start_row, end_row, features)`` with texture computed across tile edges."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB image must have shape (height, width, 3)")
    if tile_rows < 1:
        raise ValueError("tile_rows must be positive")
    height = image.shape[0]
    for start in range(0, height, tile_rows):
        end = min(start + tile_rows, height)
        padded_start, padded_end = max(0, start - 2), min(height, end + 2)
        features = extract_feature_tile(image[padded_start:padded_end])
        crop_start, crop_end = start - padded_start, end - padded_start
        yield start, end, features[crop_start:crop_end]
