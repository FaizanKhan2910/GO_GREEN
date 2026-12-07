"""Green vegetation segmentation."""

import cv2
import numpy as np
from skimage.filters import threshold_otsu


def rgb_mask(rgb: np.ndarray, exg: np.ndarray, gli: np.ndarray, config: dict) -> np.ndarray:
    """Create the configured RGB vegetation mask."""
    exg_values = exg[np.isfinite(exg)]
    otsu = threshold_otsu(exg_values) if exg_values.size else float(exg.min())
    threshold = float(np.clip(otsu, config["rgb"]["exg_clamp_min"], config["rgb"]["exg_clamp_max"]))
    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hue = hsv[:, :, 0] / 179.0
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    rgb_cfg = config["rgb"]
    hue_gate = (hue * 179.0 >= rgb_cfg["hsv_hue_min"]) & (hue * 179.0 <= rgb_cfg["hsv_hue_max"])
    hsv_gate = hue_gate & (sat >= rgb_cfg["hsv_sat_min"]) & (val >= rgb_cfg["hsv_val_min"])
    mask = (exg >= threshold) & (gli > rgb_cfg["gli_min"]) & hsv_gate
    shorter = min(mask.shape)
    kernel_size = max(3, round(shorter * rgb_cfg["morph_kernel_pct"] / 100.0))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask_u8 = mask.astype(np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    mask_u8 = remove_small_components(mask_u8, rgb_cfg["min_component_pct"])
    return mask_u8.astype(bool)


def remove_small_components(mask: np.ndarray, minimum_pct: float) -> np.ndarray:
    """Remove connected components smaller than the configured image percentage."""
    binary = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)  # type: ignore[call-overload]
    minimum = binary.size * minimum_pct / 100.0
    result = np.zeros_like(binary)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= minimum:
            result[labels == label] = 255
    return result


def rgb_density(exg: np.ndarray, mask: np.ndarray, cuts: list[float]) -> dict[str, float]:
    """Calculate RGB ExG density shares inside the mask."""
    values = exg[mask]
    if values.size == 0:
        return {"sparse": 0.0, "moderate": 0.0, "dense": 0.0}
    sparse_cut, dense_cut = cuts
    sparse = np.count_nonzero(values < sparse_cut)
    moderate = np.count_nonzero((values >= sparse_cut) & (values <= dense_cut))
    dense = np.count_nonzero(values > dense_cut)
    total = sparse + moderate + dense
    return {"sparse": round(sparse / total * 100, 1), "moderate": round(moderate / total * 100, 1),
            "dense": round(dense / total * 100, 1)}


def ndvi_mask(index: np.ndarray, threshold: float) -> np.ndarray:
    """Create an NDVI vegetation mask and expose invalid pixels separately."""
    return np.isfinite(index) & (index >= threshold)
