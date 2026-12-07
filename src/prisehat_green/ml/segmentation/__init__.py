"""Hybrid SLIC superpixel + multi-index + texture-aware RGB vegetation segmentation."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.segmentation import slic

from ..vegetation_indices import RGBIndexBundle


@dataclass(frozen=True)
class HybridSegmentationResult:
    """Outputs of the hybrid superpixel + spectral-proxy vegetation segmentation."""

    vegetation_mask: np.ndarray
    class_map: np.ndarray
    confidence_map: np.ndarray
    superpixel_labels: np.ndarray
    synthetic_green_suspect_mask: np.ndarray
    uniform_green_pct: float
    warnings: tuple[str, ...]


def _compute_superpixels(rgb: np.ndarray) -> np.ndarray:
    """Compute resolution-adaptive SLIC superpixels efficiently on CPU."""
    height, width = rgb.shape[:2]
    longest = max(height, width)
    max_slic_side = 512
    if longest > max_slic_side:
        scale = max_slic_side / longest
        small_w = max(16, round(width * scale))
        small_h = max(16, round(height * scale))
        work = cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
    else:
        work = rgb
    n_segments = int(np.clip((work.shape[0] * work.shape[1]) / 220, 64, 900))
    labels = slic(
        work.astype(np.float32) / 255.0,
        n_segments=n_segments,
        compactness=12.0,
        sigma=1.0,
        start_label=1,
        channel_axis=-1,
    ).astype(np.int32)
    if longest > max_slic_side:
        labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    return labels


def segment_vegetation_hybrid(
    rgb: np.ndarray,
    indices: RGBIndexBundle,
    baseline_mask: np.ndarray,
    config: dict[str, Any],
) -> HybridSegmentationResult:
    """Fuse pixel-level vegetation indices, CIE LAB/HSV gates, SLIC superpixels, and texture."""
    rgb_cfg = config["rgb"]
    exg = indices.exg
    exgr = indices.exgr
    gli = indices.gli
    vari = indices.vari
    hue = indices.hsv[:, :, 0]
    sat = indices.hsv[:, :, 1]
    val = indices.hsv[:, :, 2]
    lab_a = indices.lab[:, :, 1]
    lab_b = indices.lab[:, :, 2]

    finite_exg = exg[np.isfinite(exg)]
    otsu = float(threshold_otsu(finite_exg)) if finite_exg.size and finite_exg.max() > finite_exg.min() else 0.10
    exg_thresh = float(np.clip(otsu, rgb_cfg["exg_clamp_min"], rgb_cfg["exg_clamp_max"]))

    hue_gate = (hue >= rgb_cfg["hsv_hue_min"]) & (hue <= rgb_cfg["hsv_hue_max"])
    # Reject cyan/blue-green paint where blue approaches or exceeds green
    raw_f = rgb.astype(np.float32) / 255.0
    not_cyan_paint = raw_f[:, :, 2] <= (raw_f[:, :, 1] * 0.94 + 0.02)
    pixel_veg = (
        (exg >= exg_thresh)
        & (gli > rgb_cfg["gli_min"])
        & (exgr > -0.02)
        & hue_gate
        & (sat >= rgb_cfg["hsv_sat_min"])
        & (val >= rgb_cfg["hsv_val_min"])
        & (lab_a < -3.0)
        & not_cyan_paint
    )

    # Textured dry / senescent vegetation inside foliage-like brownish-yellow regions (not flat paint)
    dry_textured = (
        ~pixel_veg
        & (hue >= 14.0)
        & (hue < rgb_cfg["hsv_hue_min"])
        & (sat >= 0.18)
        & (sat <= 0.72)
        & (val >= 0.14)
        & (val <= 0.85)
        & (lab_b > 12.0)
        & (lab_a >= -4.0)
        & (lab_a <= 14.0)
        & (indices.gray_std_5x5 >= 0.015)
        & (indices.exg_std_5x5 >= 0.008)
    )

    # SLIC superpixel region refinement
    sp_labels = _compute_superpixels(rgb)
    flat_sp = sp_labels.ravel()
    sp_count = int(flat_sp.max()) + 1
    sp_size = np.bincount(flat_sp, minlength=sp_count).astype(np.float32)
    safe_size = np.maximum(sp_size, 1.0)
    sp_veg_frac = np.bincount(flat_sp, weights=pixel_veg.ravel().astype(np.float32), minlength=sp_count) / safe_size
    sp_exgr_mean = np.bincount(flat_sp, weights=exgr.ravel(), minlength=sp_count) / safe_size
    sp_laba_mean = np.bincount(flat_sp, weights=lab_a.ravel(), minlength=sp_count) / safe_size
    sp_dry_frac = np.bincount(flat_sp, weights=dry_textured.ravel().astype(np.float32), minlength=sp_count) / safe_size

    # Superpixel-level coherence: promote coherent canopies, suppress tiny stray specks
    sp_active = (sp_veg_frac >= 0.45) | ((sp_veg_frac >= 0.28) & (sp_exgr_mean > 0.03) & (sp_laba_mean < -6.0))
    refined_veg = (sp_active[sp_labels] & (pixel_veg | ((exg >= exg_thresh * 0.85) & (lab_a < -4.0) & not_cyan_paint)))

    # Keep small solid-color / narrow-stripe compatibility with baseline mask when regions are tiny
    if float(np.mean(baseline_mask)) > 0.90 and float(np.mean(refined_veg)) < float(np.mean(baseline_mask)):
        refined_veg = refined_veg | baseline_mask

    # Morphological cleanup + connected component filtering
    shorter = min(refined_veg.shape)
    kernel_size = max(3, round(shorter * rgb_cfg["morph_kernel_pct"] / 100.0))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    veg_u8 = refined_veg.astype(np.uint8)
    veg_u8 = cv2.morphologyEx(veg_u8, cv2.MORPH_OPEN, kernel)
    veg_u8 = cv2.morphologyEx(veg_u8, cv2.MORPH_CLOSE, kernel)

    comp_count, comp_labels, stats, _ = cv2.connectedComponentsWithStats(veg_u8, connectivity=8)
    min_area = veg_u8.size * float(rgb_cfg["min_component_pct"]) / 100.0
    keep = np.zeros(comp_count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    active_green = keep[comp_labels]

    # Dry vegetation superpixels (kept separate from active green unless textured foliage)
    sp_dry_active = (~sp_active) & (sp_dry_frac >= 0.40)
    dry_mask = sp_dry_active[sp_labels] & dry_textured & (~active_green)
    # Remove tiny dry-mask noise
    dry_u8: np.ndarray = dry_mask.astype(np.uint8)
    dry_count, dry_labels, dry_stats, _ = cv2.connectedComponentsWithStats(dry_u8, 8)  # type: ignore[call-overload]
    dry_keep = np.zeros(dry_count, dtype=bool)
    dry_keep[1:] = dry_stats[1:, cv2.CC_STAT_AREA] >= max(16.0, min_area)
    dry_mask = dry_keep[dry_labels]

    # Multiclass semantic map: 0=Non-veg, 1=Healthy/Dense, 2=Moderate/Sparse, 3=Dry/Stressed
    class_map = np.zeros(rgb.shape[:2], dtype=np.uint8)
    healthy_mask = active_green & ((exgr >= 0.08) & (vari >= 0.0) & (lab_a <= -9.0))
    sparse_mask = active_green & (~healthy_mask)
    class_map[healthy_mask] = 1
    class_map[sparse_mask] = 2
    class_map[dry_mask] = 3
    vegetation_mask = np.isin(class_map, (1, 2, 3))

    # Detect suspiciously uniform low-texture green surfaces (paint, turf, nets)
    low_texture_green = (
        active_green
        & (indices.gray_std_5x5 < 0.008)
        & (indices.exg_std_5x5 < 0.008)
    )
    suspect_u8: np.ndarray = low_texture_green.astype(np.uint8)
    suspect_count, suspect_labels, suspect_stats, _ = cv2.connectedComponentsWithStats(
        suspect_u8, 8,
    )  # type: ignore[call-overload]
    suspect_keep = np.zeros(suspect_count, dtype=bool)
    suspect_keep[1:] = suspect_stats[1:, cv2.CC_STAT_AREA] >= max(256, int(rgb.shape[0] * rgb.shape[1] * 0.01))
    synthetic_suspect_mask = suspect_keep[suspect_labels]
    uniform_green_pct = round(float(np.mean(synthetic_suspect_mask) * 100.0), 1)

    # Continuous confidence [0.05, 0.99] from decision margin + texture/shadow penalties
    margin = np.abs(exg - exg_thresh) * 2.4 + np.clip(-lab_a / 40.0, 0.0, 0.45) * active_green.astype(np.float32)
    base_conf = np.clip(0.52 + margin * 0.35 + (np.abs(exgr) * 0.25), 0.35, 0.97)
    # Shadow uncertainty
    low_light = val < 0.18
    base_conf = np.where(low_light, np.minimum(base_conf, 0.58), base_conf)
    # Dry vegetation is harder to separate from soil/dry material in RGB
    base_conf = np.where(dry_mask, np.minimum(base_conf, 0.68), base_conf)
    # Flat low-texture green reduces confidence against paint/turf false positives
    base_conf = np.where(synthetic_suspect_mask, np.minimum(base_conf, 0.46), base_conf)
    confidence_map = np.clip(base_conf, 0.05, 0.99).astype(np.float32)

    warnings: list[str] = []
    veg_fraction = float(np.mean(vegetation_mask))
    if (
        min(rgb.shape[:2]) >= 160
        and 0.02 < veg_fraction < 0.92
        and uniform_green_pct >= 15.0
    ):
        warnings.append("LOW_TEXTURE_GREEN_DETECTED")
    if float(np.mean(val < 0.16)) > 0.35:
        warnings.append("HIGH_SHADOW_OR_LOW_LIGHT")

    return HybridSegmentationResult(
        vegetation_mask=vegetation_mask,
        class_map=class_map,
        confidence_map=confidence_map,
        superpixel_labels=sp_labels,
        synthetic_green_suspect_mask=synthetic_suspect_mask,
        uniform_green_pct=uniform_green_pct,
        warnings=tuple(warnings),
    )


__all__ = ["HybridSegmentationResult", "segment_vegetation_hybrid"]
