"""Vegetation health indicators for RGB proxies and multispectral NDVI."""

from typing import Any

import numpy as np

from ..vegetation_indices import RGBIndexBundle


def compute_rgb_health_indicators(
    rgb: np.ndarray,
    indices: RGBIndexBundle,
    vegetation_mask: np.ndarray,
    class_map: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, Any]:
    """Estimate RGB vegetation greenness, yellowing/stress, and dry foliage shares."""
    veg = np.asarray(vegetation_mask, dtype=bool) & np.asarray(valid_mask, dtype=bool)
    veg_count = int(np.count_nonzero(veg))
    if veg_count == 0:
        return {
            "status": "estimate",
            "is_true_chlorophyll_measurement": False,
            "greenness_proxy_mean": 0.0,
            "chlorophyll_proxy_score": 0.0,
            "vari_mean": 0.0,
            "exgr_mean": 0.0,
            "healthy_green_pct_of_veg": 0.0,
            "yellowing_stress_pct_of_veg": 0.0,
            "dry_senescent_pct_of_veg": 0.0,
            "color_variation_std": 0.0,
            "limitations": (
                "RGB imagery cannot measure true chlorophyll or cellular water stress. "
                "Indicators are visual greenness/chromatic proxies only; true NDVI requires NIR."
            ),
        }

    exg_vals = indices.exg[veg]
    exgr_vals = indices.exgr[veg]
    vari_vals = indices.vari[veg]
    hue = indices.hsv[:, :, 0]
    lab_a = indices.lab[:, :, 1]
    lab_b = indices.lab[:, :, 2]

    # Yellowing / chlorosis proxy inside vegetation: hue shifted toward yellow (18..36) or high +b* relative to -a*
    yellowing = veg & (
        ((hue >= 18.0) & (hue < 36.0))
        | ((lab_b > 18.0) & (lab_a > -8.0))
    )
    dry_class = veg & (class_map == 3)
    healthy_class = veg & (class_map == 1) & (~yellowing)

    # Normalized 0-100 visual greenness proxy from ExGR and VARI
    greenness_raw = float(np.clip((float(exgr_vals.mean()) + 0.05) / 0.45, 0.0, 1.0))
    vari_norm = float(np.clip((float(vari_vals.mean()) + 0.2) / 0.7, 0.0, 1.0))
    chlorophyll_proxy = round((0.6 * greenness_raw + 0.4 * vari_norm) * 100.0, 1)

    color_var = round(float(np.std(lab_a[veg]) + np.std(lab_b[veg])) / 2.0, 2)

    return {
        "status": "estimate",
        "is_true_chlorophyll_measurement": False,
        "greenness_proxy_mean": round(float(exg_vals.mean()), 4),
        "chlorophyll_proxy_score": chlorophyll_proxy,
        "vari_mean": round(float(vari_vals.mean()), 4),
        "exgr_mean": round(float(exgr_vals.mean()), 4),
        "healthy_green_pct_of_veg": round(float(np.count_nonzero(healthy_class) / veg_count * 100.0), 1),
        "yellowing_stress_pct_of_veg": round(float(np.count_nonzero(yellowing) / veg_count * 100.0), 1),
        "dry_senescent_pct_of_veg": round(float(np.count_nonzero(dry_class) / veg_count * 100.0), 1),
        "color_variation_std": color_var,
        "limitations": (
            "RGB-only analysis cannot confirm biological plant health or true chlorophyll concentration. "
            "Shadowing, camera white balance, wet foliage, and painted/artificial surfaces affect color indices."
        ),
    }


def compute_multispectral_health_indicators(
    ndvi_map: np.ndarray,
    vegetation_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute true NDVI-based vegetation vigor metrics for multispectral GeoTIFFs."""
    veg = np.asarray(vegetation_mask, dtype=bool) & np.asarray(valid_mask, dtype=bool) & np.isfinite(ndvi_map)
    veg_count = int(np.count_nonzero(veg))
    if veg_count == 0:
        return {
            "status": "measured",
            "is_true_chlorophyll_measurement": False,
            "ndvi_mean_veg": 0.0,
            "ndvi_p90_veg": 0.0,
            "high_vigor_pct_of_veg": 0.0,
            "moderate_vigor_pct_of_veg": 0.0,
            "low_vigor_stressed_pct_of_veg": 0.0,
            "limitations": "No vegetation pixels met the NDVI threshold.",
        }
    vals = ndvi_map[veg]
    high = np.count_nonzero(vals >= 0.60)
    mod = np.count_nonzero((vals >= 0.35) & (vals < 0.60))
    low = np.count_nonzero(vals < 0.35)
    return {
        "status": "measured",
        "is_true_chlorophyll_measurement": False,
        "ndvi_mean_veg": round(float(vals.mean()), 4),
        "ndvi_p90_veg": round(float(np.percentile(vals, 90)), 4),
        "high_vigor_pct_of_veg": round(float(high / veg_count * 100.0), 1),
        "moderate_vigor_pct_of_veg": round(float(mod / veg_count * 100.0), 1),
        "low_vigor_stressed_pct_of_veg": round(float(low / veg_count * 100.0), 1),
        "limitations": (
            "True NDVI captures red/NIR reflectance contrast and photosynthetic vigor, "
            "but cannot diagnose specific diseases, pests, or nutrient deficiencies without field inspection."
        ),
    }


__all__ = ["compute_multispectral_health_indicators", "compute_rgb_health_indicators"]
