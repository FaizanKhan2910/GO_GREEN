"""Non-vegetation land-cover estimation and semantic class definitions."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..vegetation_indices import RGBIndexBundle

NON_VEGETATION_CLASSES = (
    "vegetation_masked",
    "built_up_pavement",
    "bare_soil",
    "water",
    "deep_shadow",
    "other_non_vegetation",
)


@dataclass(frozen=True)
class EnvironmentalSurfaceResult:
    """Heuristic RGB land-cover map and summary shares for non-vegetation pixels."""

    non_veg_map: np.ndarray
    shares_of_valid_pct: dict[str, float]
    green_to_built_up_ratio: float | None
    status: str = "estimate"


def classify_non_vegetation(
    rgb: np.ndarray,
    indices: RGBIndexBundle,
    vegetation_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> EnvironmentalSurfaceResult:
    """Classify non-vegetation pixels into heuristic urban/environmental categories."""
    non_veg = valid_mask & (~vegetation_mask)
    non_veg_map = np.zeros(rgb.shape[:2], dtype=np.uint8)

    hue = indices.hsv[:, :, 0]
    sat = indices.hsv[:, :, 1]
    val = indices.hsv[:, :, 2]
    lab_a = indices.lab[:, :, 1]
    lab_b = indices.lab[:, :, 2]
    raw_f = rgb.astype(np.float32) / 255.0
    r, g, b = raw_f[:, :, 0], raw_f[:, :, 1], raw_f[:, :, 2]

    # Class 4: Deep shadow (very low luminance across channels)
    shadow = non_veg & (val < 0.16)
    # Class 3: Water (cool blue/cyan dominance or dark-neutral reflective water with low texture)
    water = (
        non_veg
        & (~shadow)
        & (
            ((hue >= 88.0) & (hue <= 135.0) & (sat >= 0.18) & (b > r * 1.08))
            | ((b > g) & (b > r * 1.15) & (val < 0.65) & (indices.gray_std_5x5 < 0.03))
        )
    )
    # Class 2: Bare soil / earth (warm reddish-yellow-brown hues, positive LAB a* & b*)
    soil = (
        non_veg
        & (~shadow)
        & (~water)
        & (hue >= 6.0)
        & (hue <= 28.0)
        & (sat >= 0.16)
        & (lab_a >= 2.0)
        & (lab_b >= 10.0)
    )
    # Class 1: Built-up / concrete / road / pavement (low-saturation neutral grey/asphalt/bright stone)
    built_up = (
        non_veg
        & (~shadow)
        & (~water)
        & (~soil)
        & (sat < 0.22)
        & (val >= 0.16)
    )
    # Class 5: Other non-vegetation (bright sky, vehicles, painted surfaces, etc.)
    other = non_veg & (~shadow) & (~water) & (~soil) & (~built_up)

    non_veg_map[built_up] = 1
    non_veg_map[soil] = 2
    non_veg_map[water] = 3
    non_veg_map[shadow] = 4
    non_veg_map[other] = 5

    valid_count = max(1, int(np.count_nonzero(valid_mask)))
    built_up_pct = round(float(np.count_nonzero(built_up) / valid_count * 100.0), 1)
    soil_pct = round(float(np.count_nonzero(soil) / valid_count * 100.0), 1)
    water_pct = round(float(np.count_nonzero(water) / valid_count * 100.0), 1)
    shadow_pct = round(float(np.count_nonzero(shadow) / valid_count * 100.0), 1)
    other_pct = round(float(np.count_nonzero(other) / valid_count * 100.0), 1)
    veg_count = int(np.count_nonzero(vegetation_mask & valid_mask))
    built_count = int(np.count_nonzero(built_up))
    green_to_built = round(veg_count / built_count, 3) if built_count > 0 else None

    return EnvironmentalSurfaceResult(
        non_veg_map=non_veg_map,
        shares_of_valid_pct={
            "built_up_pavement_pct": built_up_pct,
            "bare_soil_pct": soil_pct,
            "water_pct": water_pct,
            "shadow_pct": shadow_pct,
            "other_non_vegetation_pct": other_pct,
        },
        green_to_built_up_ratio=green_to_built,
    )


def summarize_multispectral_environmental(valid_mask: np.ndarray, vegetation_mask: np.ndarray) -> dict[str, Any]:
    """Return explicit unavailable markers for RGB-only surface classes on NIR+Red GeoTIFFs."""
    return {
        "status": "unavailable",
        "reason": "Full visible-band land-cover breakdown requires calibrated RGB + surface classification.",
        "built_up_pavement_pct": None,
        "bare_soil_pct": None,
        "water_pct": None,
        "shadow_pct": None,
        "other_non_vegetation_pct": None,
        "green_to_built_up_ratio": None,
        "non_vegetation_pct": round(float(np.count_nonzero(valid_mask & ~vegetation_mask) / max(1, int(np.count_nonzero(valid_mask))) * 100.0), 1),
    }


__all__ = [
    "EnvironmentalSurfaceResult",
    "NON_VEGETATION_CLASSES",
    "classify_non_vegetation",
    "summarize_multispectral_environmental",
]
