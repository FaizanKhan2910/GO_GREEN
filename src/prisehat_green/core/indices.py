"""Vegetation index calculations."""

from typing import Any

import numpy as np


def normalize_illumination(rgb: np.ndarray) -> np.ndarray:
    """Apply gray-world channel scaling to an RGB float image."""
    spatial_std = rgb.std(axis=(0, 1))
    if bool(np.all(spatial_std < 1e-3)):
        return rgb.copy()
    means = rgb.mean(axis=(0, 1), dtype=np.float64)
    target = float(means.mean())
    scaled = rgb * (target / np.maximum(means, 1e-6))[None, None, :]
    return np.clip(scaled, 0.0, 1.0).astype(np.float32)


def rgb_indices(rgb: np.ndarray, normalize: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ExG, GLI and VARI indices."""
    image = rgb.astype(np.float32) / 255.0
    if normalize:
        image = normalize_illumination(image)
    eps = 1e-6
    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]
    s = red + green + blue + eps
    g = green / s
    r = red / s
    b = blue / s
    exg = 2.0 * g - r - b
    gli = (2.0 * green - red - blue) / (2.0 * green + red + blue + eps)
    vari = np.clip((green - red) / (green + red - blue + eps), -1.0, 1.0)
    return exg.astype(np.float32), gli.astype(np.float32), vari.astype(np.float32)


def reflectance(red: np.ndarray, nir: np.ndarray, red_dtype: np.dtype[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Scale Red and NIR bands to reflectance."""
    def scale(band: np.ndarray) -> np.ndarray:
        if np.issubdtype(red_dtype, np.integer):
            maximum = float(np.iinfo(red_dtype).max)
            if maximum > 1.5:
                if maximum <= 10000:
                    return band.astype(np.float32) / 10000.0
                return band.astype(np.float32) / maximum
        band = band.astype(np.float32)
        return band if float(np.nanmax(band)) <= 1.5 else band / np.nanmax(band)

    return scale(red), scale(nir)


def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Compute NDVI and return NaN for invalid pixels."""
    red_f = red.astype(np.float32)
    nir_f = nir.astype(np.float32)
    denominator = nir_f + red_f
    valid = np.isfinite(red_f) & np.isfinite(nir_f) & (denominator != 0)
    result = np.full(red_f.shape, np.nan, dtype=np.float32)
    np.divide(nir_f - red_f, denominator, out=result, where=valid)
    return result
