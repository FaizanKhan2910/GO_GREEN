"""Segmentation, confidence, density, contour, instance, and comparison visualizations."""

from typing import Any

import cv2
import numpy as np

from ..postprocessing import extract_contours

SEMANTIC_PALETTE = np.asarray([
    [72, 82, 92],       # 0: Non-vegetation
    [28, 145, 78],      # 1: Healthy / Dense vegetation
    [134, 194, 62],     # 2: Moderate / Sparse vegetation
    [196, 152, 68],     # 3: Dry / Stressed vegetation
], dtype=np.uint8)

NON_VEG_PALETTE = np.asarray([
    [22, 54, 46],       # 0: Vegetation (masked out)
    [120, 128, 140],    # 1: Built-up / pavement
    [173, 122, 74],     # 2: Bare soil
    [45, 132, 196],     # 3: Water
    [32, 36, 48],       # 4: Deep shadow
    [196, 198, 206],    # 5: Other non-vegetation
], dtype=np.uint8)


def render_overlay(original: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blend the vegetation mask cleanly onto the RGB image with contours."""
    overlay = original.astype(np.float32)
    green = np.array([16, 205, 118], dtype=np.float32)
    veg = np.asarray(mask, dtype=bool)
    overlay[veg] = overlay[veg] * 0.58 + green * 0.42
    result = np.clip(overlay, 0, 255).astype(np.uint8)
    contours, _ = extract_contours(veg)
    cv2.drawContours(result, contours, -1, (0, 230, 118), 1)
    return result


def render_mask(mask: np.ndarray) -> np.ndarray:
    """Render a binary 0/255 vegetation mask."""
    return np.asarray(mask, dtype=bool).astype(np.uint8) * 255


def render_heatmap(index: np.ndarray, value_range: tuple[float, float] = (-0.2, 0.8)) -> np.ndarray:
    """Render a finite-safe fixed-scale RGB index/probability heatmap."""
    values = np.asarray(index, dtype=np.float32)
    if values.ndim != 2 or min(values.shape) < 1:
        raise ValueError("Heatmap input must be a non-empty 2D array")
    minimum, maximum = value_range
    if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum >= maximum:
        raise ValueError("Heatmap value range must contain finite increasing bounds")
    finite_values = np.nan_to_num(values, nan=minimum, posinf=maximum, neginf=minimum)
    scaled = np.clip((finite_values - minimum) / (maximum - minimum), 0.0, 1.0)
    colorized_bgr = cv2.applyColorMap(np.rint(scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.cvtColor(colorized_bgr, cv2.COLOR_BGR2RGB)


def render_multiclass(class_map: np.ndarray) -> np.ndarray:
    """Render class IDs 0..3 with a consistent semantic vegetation palette."""
    classes = np.asarray(class_map)
    if classes.ndim != 2 or not np.isin(classes, (0, 1, 2, 3)).all():
        raise ValueError("Multiclass map must contain only class IDs 0..3")
    return SEMANTIC_PALETTE[classes.astype(np.uint8)]


def render_instances(
    original: np.ndarray,
    instance_map: np.ndarray,
    regions: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Render uniquely colored vegetation canopy/patch instances blended with boundaries."""
    inst = np.asarray(instance_map, dtype=np.int32)
    max_id = int(inst.max(initial=0))
    canvas = (original.astype(np.float32) * 0.35).astype(np.uint8)
    if max_id == 0:
        return canvas

    # Golden-angle HSV palette so adjacent IDs have strongly distinct colors
    palette = np.zeros((max_id + 1, 3), dtype=np.uint8)
    for idx in range(1, max_id + 1):
        hue = int((idx * 137.508) % 180)
        sat = 210 if idx % 2 == 0 else 245
        val = 235 if idx % 3 != 0 else 200
        bgr = cv2.cvtColor(np.array([[[hue, sat, val]]], dtype=np.uint8), cv2.COLOR_HSV2RGB)[0, 0]
        palette[idx] = bgr

    colored = palette[inst]
    active = inst > 0
    blended = canvas.astype(np.float32)
    blended[active] = original.astype(np.float32)[active] * 0.30 + colored.astype(np.float32)[active] * 0.70
    out = np.clip(blended, 0, 255).astype(np.uint8)

    # Draw region boundaries
    shifted_x = np.zeros_like(inst)
    shifted_x[:, 1:] = inst[:, :-1]
    shifted_y = np.zeros_like(inst)
    shifted_y[1:, :] = inst[:-1, :]
    edges = active & ((inst != shifted_x) | (inst != shifted_y))
    out[edges] = (255, 255, 255)

    # Annotate top regions when image size allows readable labels
    if regions and min(out.shape[:2]) >= 120:
        font_scale = max(0.36, min(0.65, min(out.shape[:2]) / 900.0))
        for region in regions[:12]:
            if region["area_px"] < 120:
                continue
            cx, cy = int(round(region["centroid_px"][0])), int(round(region["centroid_px"][1]))
            label = f"#{region['region_id']}"
            cv2.putText(out, label, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def render_contours(original: np.ndarray, class_map: np.ndarray, instance_map: np.ndarray) -> np.ndarray:
    """Render high-contrast semantic and instance boundaries over the original image."""
    out = original.copy()
    thickness = max(1, min(3, min(out.shape[:2]) // 360))
    # Draw vegetation outer contours in vivid cyan-green
    veg_contours, _ = extract_contours(np.isin(class_map, (1, 2, 3)))
    cv2.drawContours(out, veg_contours, -1, (0, 245, 160), thickness)
    # Draw dry/stressed contours in amber
    dry_contours, _ = extract_contours(class_map == 3)
    if dry_contours:
        cv2.drawContours(out, dry_contours, -1, (255, 190, 60), thickness)
    # Draw internal watershed splits in crisp white
    inst = np.asarray(instance_map, dtype=np.int32)
    active = inst > 0
    sx = np.zeros_like(inst)
    sx[:, 1:] = inst[:, :-1]
    sy = np.zeros_like(inst)
    sy[1:, :] = inst[:-1, :]
    splits = active & ((inst != sx) | (inst != sy))
    out[splits] = (240, 255, 250)
    return out


def render_density_map(local_density: np.ndarray, vegetation_mask: np.ndarray) -> np.ndarray:
    """Render local fractional vegetation density map (0..1) masked gently on non-veg."""
    heat = render_heatmap(local_density, (0.0, 1.0)).astype(np.float32)
    veg = np.asarray(vegetation_mask, dtype=bool)
    bg = np.array([18, 30, 36], dtype=np.float32)
    result = np.where(veg[..., None], heat, heat * 0.25 + bg * 0.75)
    return np.clip(result, 0, 255).astype(np.uint8)


def render_confidence_map(confidence_map: np.ndarray) -> np.ndarray:
    """Render per-pixel classification confidence [0, 1] using Viridis/Turbo scale."""
    vals = np.clip(np.asarray(confidence_map, dtype=np.float32), 0.0, 1.0)
    colorized = cv2.applyColorMap(np.rint(vals * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    return cv2.cvtColor(colorized, cv2.COLOR_BGR2RGB)


def render_non_vegetation_map(non_veg_map: np.ndarray) -> np.ndarray:
    """Render the non-vegetation environmental classification map."""
    classes = np.clip(np.asarray(non_veg_map, dtype=np.uint8), 0, len(NON_VEG_PALETTE) - 1)
    return NON_VEG_PALETTE[classes]


def render_comparison(original: np.ndarray, analyzed: np.ndarray) -> np.ndarray:
    """Render a side-by-side comparison composite with header labels."""
    h, w = original.shape[:2]
    header_h = max(28, min(44, h // 12))
    gap = 4
    canvas = np.full((h + header_h, w * 2 + gap, 3), 12, dtype=np.uint8)
    canvas[header_h:, 0:w] = original
    canvas[header_h:, w + gap:w * 2 + gap] = analyzed
    font_scale = max(0.42, min(0.75, w / 650.0))
    y_text = int(header_h * 0.68)
    cv2.putText(canvas, "ORIGINAL", (12, y_text), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (220, 240, 238), 1, cv2.LINE_AA)
    cv2.putText(canvas, "SEGMENTATION OVERLAY", (w + gap + 12, y_text), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (94, 234, 212), 1, cv2.LINE_AA)
    return canvas


def render_legend() -> np.ndarray:
    """Render legend for the 4-class semantic vegetation palette."""
    labels = ("Non-vegetation", "Dense / Healthy veg", "Moderate / Sparse veg", "Dry / Stressed veg")
    return _render_swatch_legend(labels, SEMANTIC_PALETTE)


def render_non_vegetation_legend() -> np.ndarray:
    """Render legend for the non-vegetation environmental surface classes."""
    labels = ("Vegetation (masked)", "Built-up / Pavement", "Bare soil", "Water", "Deep shadow", "Other")
    return _render_swatch_legend(labels, NON_VEG_PALETTE)


def _render_swatch_legend(labels: tuple[str, ...], palette: np.ndarray) -> np.ndarray:
    canvas = np.full((18 + len(labels) * 25, 360, 3), 255, dtype=np.uint8)
    for index, label in enumerate(labels):
        y = 22 + index * 25
        color = tuple(int(c) for c in palette[index])
        cv2.rectangle(canvas, (12, y - 11), (30, y + 5), color, -1)
        cv2.putText(canvas, label, (42, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 40, 50), 1, cv2.LINE_AA)
    return canvas


def render_heatmap_legend(
    value_range: tuple[float, float] = (-0.2, 0.8),
    colormap: int = cv2.COLORMAP_TURBO,
) -> np.ndarray:
    """Render a labeled scale for a fixed-range heatmap."""
    minimum, maximum = value_range
    if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum >= maximum:
        raise ValueError("Heatmap value range must contain finite increasing bounds")
    height, width = 32, 240
    values = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ramp = np.rint(np.repeat(values, height, axis=0) * 255).astype(np.uint8)
    strip = cv2.cvtColor(cv2.applyColorMap(ramp, colormap), cv2.COLOR_BGR2RGB)
    canvas = np.full((height + 36, width + 76, 3), 255, dtype=np.uint8)
    canvas[0:height, 36:36 + width] = strip
    cv2.putText(canvas, f"{minimum:.1f}", (4, height + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 40, 50), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{maximum:.1f}", (width + 32, height + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 40, 50), 1, cv2.LINE_AA)
    return canvas


__all__ = [
    "NON_VEG_PALETTE",
    "SEMANTIC_PALETTE",
    "render_comparison",
    "render_confidence_map",
    "render_contours",
    "render_density_map",
    "render_heatmap",
    "render_heatmap_legend",
    "render_instances",
    "render_legend",
    "render_mask",
    "render_multiclass",
    "render_non_vegetation_legend",
    "render_non_vegetation_map",
    "render_overlay",
]
