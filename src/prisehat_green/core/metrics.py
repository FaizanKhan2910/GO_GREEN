"""Analysis metrics."""

from typing import Any

import numpy as np

from .validate import ValidationError


def calculate_metrics(index: np.ndarray, mask: np.ndarray, valid: np.ndarray,
                     density: dict[str, float], area_m2: dict[str, float] | None = None) -> dict[str, Any]:
    """Calculate coverage and index metrics for the valid image pixels."""
    total_pixels = int(valid.size)
    valid_pixels = int(np.count_nonzero(valid))
    if valid_pixels == 0:
        raise ValidationError("NO_VALID_PIXELS", "No valid pixels remain for analysis")
    green_pixels = int(np.count_nonzero(mask & valid))
    non_vegetation_pixels = valid_pixels - green_pixels
    invalid_pixels = total_pixels - valid_pixels
    coverage = round(100 * green_pixels / valid_pixels, 1)
    non_veg_coverage = round(max(0.0, 100.0 - coverage), 1)
    veg_ratio = round(green_pixels / non_vegetation_pixels, 3) if non_vegetation_pixels > 0 else None
    inside = index[mask & valid]
    inside = inside[np.isfinite(inside)]
    mean_index = round(float(inside.mean()), 4) if inside.size else 0.0
    p90_index = round(float(np.percentile(inside, 90)), 4) if inside.size else 0.0
    result: dict[str, Any] = {
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "invalid_pixels": invalid_pixels,
        "green_pixels": green_pixels,
        "non_vegetation_pixels": non_vegetation_pixels,
        "coverage_pct": coverage,
        "non_vegetation_coverage_pct": non_veg_coverage,
        "vegetation_to_non_vegetation_ratio": veg_ratio,
        "density_pct": density,
        "mean_index": mean_index,
        "p90_index": p90_index,
    }
    if area_m2:
        result.update(area_m2)
    return result


def ndvi_density(index: np.ndarray, mask: np.ndarray, config: dict[str, Any]) -> dict[str, float]:
    """Calculate NDVI sparse, moderate and dense density shares."""
    values = index[mask & np.isfinite(index)]
    if values.size == 0:
        return {"sparse": 0.0, "moderate": 0.0, "dense": 0.0}
    threshold = float(config["veg_threshold"])
    sparse_max = float(config["bands"]["sparse_max"])
    moderate_max = float(config["bands"]["moderate_max"])
    sparse = np.count_nonzero((values >= threshold) & (values < sparse_max))
    moderate = np.count_nonzero((values >= sparse_max) & (values <= moderate_max))
    dense = np.count_nonzero(values > moderate_max)
    total = sparse + moderate + dense
    return {"sparse": round(sparse / total * 100, 1), "moderate": round(moderate / total * 100, 1),
            "dense": round(dense / total * 100, 1)}
