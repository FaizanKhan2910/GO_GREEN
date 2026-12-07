"""Canopy/region instance separation and landscape-style spatial structure metrics."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .. import CLASS_NAMES


@dataclass(frozen=True)
class SpatialStructureResult:
    """Instance label map, region metadata, and vegetation spatial structure indicators."""

    instance_map: np.ndarray
    granularity: str
    granularity_note: str
    regions: list[dict[str, Any]]
    metrics: dict[str, Any]


def separate_vegetation_instances(
    vegetation_mask: np.ndarray,
    class_map: np.ndarray,
    confidence_map: np.ndarray,
    valid_mask: np.ndarray,
    pixel_area_m2: float | None = None,
) -> SpatialStructureResult:
    """Separate vegetation into distinct canopy/patch regions via distance-transform watershed."""
    veg = np.asarray(vegetation_mask, dtype=bool) & np.asarray(valid_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    height, width = veg.shape

    if min(height, width) >= 640 and np.count_nonzero(veg) > 0:
        granularity = "canopy_and_patch_regions"
    else:
        granularity = "vegetation_patches"
    granularity_note = (
        "Segmented regions represent visually separable vegetation patches or canopy clusters, "
        "not verified biological plant or individual leaf counts."
    )

    veg_count = int(np.count_nonzero(veg))
    valid_count = max(1, int(np.count_nonzero(valid)))
    if veg_count == 0:
        return SpatialStructureResult(
            instance_map=np.zeros((height, width), dtype=np.int32),
            granularity=granularity,
            granularity_note=granularity_note,
            regions=[],
            metrics={
                "instance_count": 0,
                "patch_count": 0,
                "granularity": granularity,
                "granularity_note": granularity_note,
                "average_region_area_px": 0.0,
                "median_region_area_px": 0.0,
                "largest_region_area_px": 0,
                "smallest_region_area_px": 0,
                "edge_density_pct": 0.0,
                "fragmentation_index": 0.0,
                "patch_connectivity_pct": 0.0,
                "centroid_normalized": None,
                "quadrant_distribution_pct": {
                    "top_left": 0.0, "top_right": 0.0,
                    "bottom_left": 0.0, "bottom_right": 0.0,
                },
            },
        )

    veg_u8 = veg.astype(np.uint8)
    patch_count_raw, patch_labels, patch_stats, _ = cv2.connectedComponentsWithStats(veg_u8, connectivity=8)
    patch_count = max(0, patch_count_raw - 1)

    # Distance transform + watershed to split touching canopy lobes where supported by geometry
    dist = cv2.distanceTransform(veg_u8, cv2.DIST_L2, 5)
    min_distance = max(6, int(round(min(height, width) * 0.035)))
    peaks = peak_local_max(dist, min_distance=min_distance, labels=veg_u8, threshold_abs=max(2.0, min_distance * 0.25))

    markers = np.zeros((height, width), dtype=np.int32)
    next_id = 1
    for r, c in peaks:
        markers[r, c] = next_id
        next_id += 1

    # Ensure every connected component without a local peak still gets an instance marker
    for comp_id in range(1, patch_count_raw):
        comp_mask = patch_labels == comp_id
        if not np.any(markers[comp_mask] > 0):
            ys, xs = np.nonzero(comp_mask)
            best_idx = int(np.argmax(dist[ys, xs]))
            markers[ys[best_idx], xs[best_idx]] = next_id
            next_id += 1

    raw_instances = watershed(-dist, markers, mask=veg).astype(np.int32)

    # Relabel densely 1..N sorted by descending pixel area
    unique_ids, counts = np.unique(raw_instances[raw_instances > 0], return_counts=True)
    order = np.argsort(-counts, kind="stable")
    remap = np.zeros(int(unique_ids.max(initial=0)) + 1, dtype=np.int32)
    for new_id, idx in enumerate(order, start=1):
        remap[int(unique_ids[idx])] = new_id
    instance_map = remap[raw_instances]

    sorted_areas = counts[order].astype(np.int64)
    instance_count = len(sorted_areas)

    # Boundary / edge density
    eroded = cv2.erode(veg_u8, np.ones((3, 3), dtype=np.uint8))
    boundary_pixels = int(np.count_nonzero((veg_u8 > 0) & (eroded == 0)))
    edge_density_pct = round(boundary_pixels / valid_count * 100.0, 2)

    # Patch connectivity (largest connected patch share) & fragmentation (1 - largest_patch/total_veg)
    patch_areas = patch_stats[1:, cv2.CC_STAT_AREA] if patch_count > 0 else np.array([0])
    largest_patch = int(patch_areas.max(initial=0))
    patch_connectivity_pct = round(largest_patch / veg_count * 100.0, 1)
    fragmentation_index = round(1.0 - (largest_patch / veg_count), 3) if patch_count > 1 else 0.0

    # Centroid & spatial quadrants
    ys_all, xs_all = np.nonzero(veg)
    centroid_norm = {
        "x": round(float(xs_all.mean() / max(1, width - 1)), 3),
        "y": round(float(ys_all.mean() / max(1, height - 1)), 3),
    }
    mid_y, mid_x = height // 2, width // 2
    q_tl = int(np.count_nonzero(veg[:mid_y, :mid_x]))
    q_tr = int(np.count_nonzero(veg[:mid_y, mid_x:]))
    q_bl = int(np.count_nonzero(veg[mid_y:, :mid_x]))
    q_br = int(np.count_nonzero(veg[mid_y:, mid_x:]))
    quadrants = {
        "top_left": round(q_tl / veg_count * 100.0, 1),
        "top_right": round(q_tr / veg_count * 100.0, 1),
        "bottom_left": round(q_bl / veg_count * 100.0, 1),
        "bottom_right": round(q_br / veg_count * 100.0, 1),
    }

    # Build inspectable region list for top 20 regions
    regions: list[dict[str, Any]] = []
    for inst_id in range(1, min(instance_count, 20) + 1):
        inst_mask = instance_map == inst_id
        ys, xs = np.nonzero(inst_mask)
        area_px = int(ys.size)
        cls_vals = class_map[inst_mask]
        cls_vals = cls_vals[cls_vals > 0]
        dom_cls_id = int(np.bincount(cls_vals).argmax()) if cls_vals.size else 1
        entry: dict[str, Any] = {
            "region_id": inst_id,
            "area_px": area_px,
            "share_of_vegetation_pct": round(area_px / veg_count * 100.0, 1),
            "share_of_image_pct": round(area_px / valid_count * 100.0, 1),
            "centroid_px": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
            "bbox_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "mean_confidence": round(float(confidence_map[inst_mask].mean()), 3),
            "dominant_class": CLASS_NAMES[dom_cls_id] if dom_cls_id < len(CLASS_NAMES) else "vegetation",
        }
        if pixel_area_m2 is not None:
            entry["area_m2"] = round(area_px * pixel_area_m2, 2)
        regions.append(entry)

    metrics: dict[str, Any] = {
        "instance_count": instance_count,
        "patch_count": patch_count,
        "granularity": granularity,
        "granularity_note": granularity_note,
        "average_region_area_px": round(float(sorted_areas.mean()), 1),
        "median_region_area_px": round(float(np.median(sorted_areas)), 1),
        "largest_region_area_px": int(sorted_areas[0]),
        "smallest_region_area_px": int(sorted_areas[-1]),
        "edge_density_pct": edge_density_pct,
        "fragmentation_index": fragmentation_index,
        "patch_connectivity_pct": patch_connectivity_pct,
        "centroid_normalized": centroid_norm,
        "quadrant_distribution_pct": quadrants,
    }
    if pixel_area_m2 is not None:
        metrics["average_region_area_m2"] = round(float(sorted_areas.mean()) * pixel_area_m2, 2)
        metrics["largest_region_area_m2"] = round(float(sorted_areas[0]) * pixel_area_m2, 2)

    return SpatialStructureResult(
        instance_map=instance_map,
        granularity=granularity,
        granularity_note=granularity_note,
        regions=regions,
        metrics=metrics,
    )


__all__ = ["SpatialStructureResult", "separate_vegetation_instances"]
