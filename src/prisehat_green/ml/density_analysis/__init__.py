"""Spatial vegetation density analysis with consistent denominators."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DensityAnalysisResult:
    """Local fractional canopy density map and consistent summary statistics."""

    local_density_map: np.ndarray
    density_class_map: np.ndarray
    within_vegetation_pct: dict[str, float]
    of_valid_pixels_pct: dict[str, float]
    mean_local_density: float
    methodology: str


def _normalized_percentages(counts: tuple[int, int, int]) -> dict[str, float]:
    """Compute percentages summing cleanly to 100.0% when total > 0."""
    total = sum(counts)
    if total == 0:
        return {"sparse": 0.0, "moderate": 0.0, "dense": 0.0}
    raw = [c / total * 100.0 for c in counts]
    rounded = [round(v, 1) for v in raw]
    # Reconcile 0.1 rounding drift on the largest bucket so components sum to 100.0
    diff = round(100.0 - sum(rounded), 1)
    if abs(diff) <= 0.2 and diff != 0.0:
        largest = int(np.argmax(counts))
        rounded[largest] = round(max(0.0, rounded[largest] + diff), 1)
    return {"sparse": rounded[0], "moderate": rounded[1], "dense": rounded[2]}


def compute_density_analysis(
    vegetation_mask: np.ndarray,
    valid_mask: np.ndarray,
    class_map: np.ndarray | None = None,
    spectral_index: np.ndarray | None = None,
) -> DensityAnalysisResult:
    """Compute local fractional vegetation cover map and sparse/moderate/dense breakdown."""
    veg = np.asarray(vegetation_mask, dtype=bool) & np.asarray(valid_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    shorter = min(veg.shape)
    window = max(7, int(round(shorter * 0.04)))
    if window % 2 == 0:
        window += 1

    veg_f = veg.astype(np.float32)
    valid_f = valid.astype(np.float32)
    num = cv2.boxFilter(veg_f, cv2.CV_32F, (window, window), normalize=False, borderType=cv2.BORDER_REFLECT_101)
    den = cv2.boxFilter(valid_f, cv2.CV_32F, (window, window), normalize=False, borderType=cv2.BORDER_REFLECT_101)
    local_density = np.divide(num, np.maximum(den, 1e-6), out=np.zeros_like(num), where=den > 0).astype(np.float32)
    local_density = np.clip(local_density, 0.0, 1.0)

    # Combine local spatial canopy density with spectral intensity when available
    if class_map is not None:
        # Weight local canopy fraction (70%) + semantic class vigor (30%) for RGB/ML
        vigor = np.zeros_like(local_density)
        vigor[class_map == 1] = 1.0
        vigor[class_map == 2] = 0.55
        vigor[class_map == 3] = 0.25
        combined = 0.70 * local_density + 0.30 * vigor
    elif spectral_index is not None:
        finite_idx = np.nan_to_num(spectral_index, nan=0.0)
        norm_idx = np.clip((finite_idx - 0.15) / 0.65, 0.0, 1.0)
        combined = 0.60 * local_density + 0.40 * norm_idx
    else:
        combined = local_density

    density_class_map = np.zeros(veg.shape, dtype=np.uint8)
    sparse = veg & (combined < 0.45)
    moderate = veg & (combined >= 0.45) & (combined < 0.75)
    dense = veg & (combined >= 0.75)
    density_class_map[sparse] = 1
    density_class_map[moderate] = 2
    density_class_map[dense] = 3

    sparse_n = int(np.count_nonzero(sparse))
    mod_n = int(np.count_nonzero(moderate))
    dense_n = int(np.count_nonzero(dense))
    within = _normalized_percentages((sparse_n, mod_n, dense_n))

    valid_total = max(1, int(np.count_nonzero(valid)))
    of_valid = {
        "sparse": round(sparse_n / valid_total * 100.0, 1),
        "moderate": round(mod_n / valid_total * 100.0, 1),
        "dense": round(dense_n / valid_total * 100.0, 1),
        "non_vegetation": round(int(np.count_nonzero(valid & ~veg)) / valid_total * 100.0, 1),
    }

    mean_local = round(float(local_density[veg].mean()), 3) if np.any(veg) else 0.0
    return DensityAnalysisResult(
        local_density_map=local_density,
        density_class_map=density_class_map,
        within_vegetation_pct=within,
        of_valid_pixels_pct=of_valid,
        mean_local_density=mean_local,
        methodology=(
            f"Local fractional canopy cover ({window}x{window} sliding window) combined with "
            "semantic/spectral vigor; thresholds: Sparse < 0.45, Moderate 0.45-0.75, Dense >= 0.75."
        ),
    )


__all__ = ["DensityAnalysisResult", "compute_density_analysis"]
