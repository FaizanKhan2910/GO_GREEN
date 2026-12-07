"""RGB and spectral vegetation index computations."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RGBIndexBundle:
    """Multi-index spectral proxy, color-space, and texture arrays for an RGB image."""

    exg: np.ndarray
    exr: np.ndarray
    exgr: np.ndarray
    gli: np.ndarray
    vari: np.ndarray
    cive: np.ndarray
    ngrdi: np.ndarray
    hsv: np.ndarray
    lab: np.ndarray
    gray_std_5x5: np.ndarray
    exg_std_5x5: np.ndarray
    gradient_mag: np.ndarray


def compute_rgb_vegetation_indices(
    rgb: np.ndarray,
    normalized_rgb: np.ndarray | None = None,
) -> RGBIndexBundle:
    """Compute RGB vegetation proxy indices, HSV/LAB spaces, and local texture maps."""
    image_u8 = np.asarray(rgb, dtype=np.uint8)
    rgb_f = (
        np.asarray(normalized_rgb, dtype=np.float32)
        if normalized_rgb is not None
        else image_u8.astype(np.float32) / 255.0
    )
    eps = 1e-6
    r = rgb_f[:, :, 0]
    g = rgb_f[:, :, 1]
    b = rgb_f[:, :, 2]

    total = r + g + b + eps
    rn = r / total
    gn = g / total
    bn = b / total

    exg = (2.0 * gn - rn - bn).astype(np.float32)
    exr = (1.4 * rn - gn).astype(np.float32)
    exgr = (exg - exr).astype(np.float32)
    gli = ((2.0 * g - r - b) / (2.0 * g + r + b + eps)).astype(np.float32)
    vari = np.clip((g - r) / (g + r - b + eps), -1.0, 1.0).astype(np.float32)
    ngrdi = np.clip((g - r) / (g + r + eps), -1.0, 1.0).astype(np.float32)
    # CIVE scaled to [0, 1] channels (Kataoka et al., adapted normalized form)
    cive = (0.441 * r - 0.811 * g + 0.385 * b + 0.07368).astype(np.float32)

    raw_f = image_u8.astype(np.float32) / 255.0
    hsv_raw = cv2.cvtColor(image_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv = np.stack((hsv_raw[:, :, 0], hsv_raw[:, :, 1] / 255.0, hsv_raw[:, :, 2] / 255.0), axis=-1)
    lab = cv2.cvtColor(raw_f, cv2.COLOR_RGB2LAB).astype(np.float32)

    gray = cv2.cvtColor(raw_f, cv2.COLOR_RGB2GRAY)
    gray_f = np.asarray(gray, dtype=np.float32)
    gray_mean = cv2.boxFilter(gray_f, cv2.CV_32F, (5, 5), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    gray_sq = cv2.boxFilter(gray_f * gray_f, cv2.CV_32F, (5, 5), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    gray_std = np.sqrt(np.maximum(gray_sq - gray_mean * gray_mean, 0.0)).astype(np.float32)

    exg_mean = cv2.boxFilter(exg, cv2.CV_32F, (5, 5), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    exg_sq = cv2.boxFilter(exg * exg, cv2.CV_32F, (5, 5), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    exg_std = np.sqrt(np.maximum(exg_sq - exg_mean * exg_mean, 0.0)).astype(np.float32)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)

    return RGBIndexBundle(
        exg=exg,
        exr=exr,
        exgr=exgr,
        gli=gli,
        vari=vari,
        cive=cive,
        ngrdi=ngrdi,
        hsv=hsv,
        lab=lab,
        gray_std_5x5=gray_std,
        exg_std_5x5=exg_std,
        gradient_mag=gradient_mag,
    )


__all__ = ["RGBIndexBundle", "compute_rgb_vegetation_indices"]
