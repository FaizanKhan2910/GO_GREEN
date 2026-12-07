"""Unified vegetation intelligence inference, scientific metric catalog, and grounded insights."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .classification import classify_non_vegetation, summarize_multispectral_environmental
from .density_analysis import compute_density_analysis
from .health_analysis import compute_multispectral_health_indicators, compute_rgb_health_indicators
from .postprocessing import density_classes as _ml_density_classes
from .preprocessing import compute_illumination_profile
from .segmentation import segment_vegetation_hybrid
from .spatial_analysis import separate_vegetation_instances
from .vegetation_indices import compute_rgb_vegetation_indices


@dataclass(frozen=True)
class IntelligenceArtifacts:
    """Pixel-level visual maps and spatial region metadata produced by inference."""

    vegetation_mask: np.ndarray
    class_map: np.ndarray
    instance_map: np.ndarray
    local_density_map: np.ndarray
    confidence_map: np.ndarray
    non_veg_map: np.ndarray
    regions: list[dict[str, Any]]
    warnings: tuple[str, ...]


def build_metric_catalog(
    metrics: dict[str, Any],
    method: dict[str, Any],
    density_detail: dict[str, Any],
    health: dict[str, Any],
    structure: dict[str, Any],
    environmental: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return full scientific metadata (formula, methodology, confidence, limitations) for each metric."""
    is_ndvi = bool(method.get("is_true_ndvi"))
    validation_status = "validated_spectral_physics" if is_ndvi else "unvalidated_rgb_proxy"
    cov = metrics["coverage_pct"]
    non_cov = metrics["non_vegetation_coverage_pct"]
    ratio = metrics["vegetation_to_non_vegetation_ratio"]
    catalog: list[dict[str, Any]] = [
        {
            "id": "vegetation_coverage_pct",
            "category": "coverage",
            "name": "Vegetation Coverage",
            "value": cov,
            "unit": "%",
            "formula": "(Vegetation Pixels / Total Valid Pixels) * 100",
            "methodology": method.get("label", "Vegetation segmentation"),
            "inputs": f"{metrics['green_pixels']} vegetation px / {metrics['valid_pixels']} valid px",
            "interpretation": (
                f"{cov}% of valid image pixels are classified as vegetation ({non_cov}% non-vegetation)."
            ),
            "confidence_status": "measured_ndvi" if is_ndvi else "rgb_estimate",
            "validation_status": validation_status,
            "limitations": (
                "True NDVI measures red/NIR contrast." if is_ndvi else
                "RGB segmentation uses visible color/superpixel/texture proxies; painted surfaces, artificial turf, and shadows can bias results."
            ),
        },
        {
            "id": "vegetation_non_vegetation_ratio",
            "category": "coverage",
            "name": "Vegetation-to-Non-Vegetation Ratio",
            "value": ratio,
            "unit": "ratio",
            "formula": "Vegetation Pixels / Non-Vegetation Valid Pixels",
            "methodology": "Ratio of segmented vegetation area to valid background pixels.",
            "inputs": f"{metrics['green_pixels']} veg px : {metrics['non_vegetation_pixels']} non-veg px",
            "interpretation": (
                "Image contains zero non-vegetation valid pixels." if ratio is None else
                f"Vegetation covers {ratio}x the area of non-vegetation surfaces."
            ),
            "confidence_status": "measured_ndvi" if is_ndvi else "rgb_estimate",
            "validation_status": validation_status,
            "limitations": "Dependent on foreground/background classification accuracy and camera perspective.",
        },
        {
            "id": "mean_local_density",
            "category": "density",
            "name": "Mean Local Canopy Density",
            "value": density_detail["mean_local_density"],
            "unit": "fraction (0-1)",
            "formula": "Mean(Local Vegetation Fraction in Sliding Window) over Vegetation Mask",
            "methodology": density_detail["methodology"],
            "inputs": "Binary vegetation mask + semantic/spectral vigor map",
            "interpretation": (
                f"Within segmented vegetation, dense={metrics['density_pct']['dense']}%, "
                f"moderate={metrics['density_pct']['moderate']}%, sparse={metrics['density_pct']['sparse']}%."
            ),
            "confidence_status": "spatial_model",
            "validation_status": validation_status,
            "limitations": "2D image density measures apparent projected canopy cover, not 3D biomass or stem density.",
        },
        {
            "id": "spectral_or_greenness_index",
            "category": "health",
            "name": "NDVI Mean" if is_ndvi else "Excess Green (ExG) Mean",
            "value": metrics["mean_index"],
            "unit": "index",
            "formula": "(NIR - Red) / (NIR + Red)" if is_ndvi else "2g - r - b (chromatic normalized RGB)",
            "methodology": "Per-pixel spectral ratio over segmented vegetation." if is_ndvi else "Chromatic greenness proxy over segmented vegetation.",
            "inputs": "Red and NIR bands" if is_ndvi else "Illuminance-normalized RGB channels",
            "interpretation": (
                f"Mean index inside vegetation is {metrics['mean_index']} (90th percentile {metrics['p90_index']})."
            ),
            "confidence_status": "measured_ndvi" if is_ndvi else "estimate_only",
            "validation_status": validation_status,
            "limitations": health.get("limitations", ""),
        },
        {
            "id": "instance_count",
            "category": "structure",
            "name": "Segmented Canopy / Patch Regions",
            "value": structure["instance_count"],
            "unit": "regions",
            "formula": "Count(Watershed-separated regions on Euclidean Distance Transform)",
            "methodology": "Distance-transform local maxima + watershed partitioning of vegetation mask.",
            "inputs": f"{structure['patch_count']} connected components -> {structure['instance_count']} separated regions",
            "interpretation": (
                f"{structure['instance_count']} visually distinct vegetation patches/canopy lobes detected "
                f"(average size {structure['average_region_area_px']} px)."
            ),
            "confidence_status": "geometric_segmentation",
            "validation_status": "structural_geometry",
            "limitations": structure["granularity_note"],
        },
        {
            "id": "fragmentation_index",
            "category": "structure",
            "name": "Vegetation Fragmentation Index",
            "value": structure["fragmentation_index"],
            "unit": "index (0-1)",
            "formula": "1 - (Largest Connected Patch Area / Total Vegetation Area)",
            "methodology": "Landscape-style dominance complement across connected vegetation components.",
            "inputs": f"Largest patch connectivity {structure['patch_connectivity_pct']}% across {structure['patch_count']} patches",
            "interpretation": (
                "0 indicates one contiguous vegetation patch; values near 1 indicate many disconnected fragments."
            ),
            "confidence_status": "geometric_segmentation",
            "validation_status": "structural_geometry",
            "limitations": "2D image framing and occlusions (poles, cars, shadows) can split physically connected canopies.",
        },
    ]
    if "chlorophyll_proxy_score" in health:
        catalog.append({
            "id": "chlorophyll_proxy_score",
            "category": "health",
            "name": "Visual Greenness / Chlorophyll Proxy",
            "value": health["chlorophyll_proxy_score"],
            "unit": "score (0-100)",
            "formula": "0.60 * norm(ExGR) + 0.40 * norm(VARI)",
            "methodology": "RGB chromatic contrast heuristic (NOT a biochemical chlorophyll measurement).",
            "inputs": f"ExGR mean={health['exgr_mean']}, VARI mean={health['vari_mean']}",
            "interpretation": (
                f"Estimated yellowing/stress share: {health['yellowing_stress_pct_of_veg']}% of vegetation; "
                f"dry/senescent share: {health['dry_senescent_pct_of_veg']}%."
            ),
            "confidence_status": "estimate_only",
            "validation_status": "unvalidated_rgb_proxy",
            "limitations": health["limitations"],
        })
    if environmental.get("status") != "unavailable":
        catalog.append({
            "id": "built_up_pavement_pct",
            "category": "environmental",
            "name": "Built-up / Pavement Estimate",
            "value": environmental.get("built_up_pavement_pct"),
            "unit": "%",
            "formula": "(Low-saturation non-shadow non-water non-veg pixels / Valid pixels) * 100",
            "methodology": "Heuristic HSV/LAB surface classification outside vegetation mask.",
            "inputs": f"Green-to-built-up ratio: {environmental.get('green_to_built_up_ratio')}",
            "interpretation": (
                f"Built-up/pavement est. {environmental.get('built_up_pavement_pct')}%, "
                f"soil {environmental.get('bare_soil_pct')}%, shadow {environmental.get('shadow_pct')}%."
            ),
            "confidence_status": "estimate_only",
            "validation_status": "unvalidated_rgb_heuristic",
            "limitations": "Bright sky, clouds, vehicles, and painted facades can overlap with built-up/other classes.",
        })
    return catalog


def generate_ai_insights(
    metrics: dict[str, Any],
    method: dict[str, Any],
    health: dict[str, Any],
    structure: dict[str, Any],
    environmental: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    """Generate structured observations strictly grounded in computed numerical outputs."""
    cov = float(metrics["coverage_pct"])
    density = metrics["density_pct"]
    is_ndvi = bool(method.get("is_true_ndvi"))
    instances = int(structure["instance_count"])
    patches = int(structure["patch_count"])
    frag = float(structure["fragmentation_index"])
    quadrants = structure.get("quadrant_distribution_pct", {})

    key_findings: list[str] = []
    positives: list[str] = []
    concerns: list[str] = []
    spatial_obs: list[str] = []
    limitations: list[str] = []
    next_steps: list[str] = []

    if cov >= 50.0:
        key_findings.append(f"Vegetation dominates the scene at {cov:.1f}% of valid pixels ({metrics['green_pixels']:,} px).")
        positives.append(f"High total canopy/green cover ({cov:.1f}%) provides strong visual shading/vegetative presence.")
    elif cov >= 20.0:
        key_findings.append(f"Moderate vegetation coverage detected at {cov:.1f}% across {instances} separated patch/canopy regions.")
        positives.append(f"Presence of {instances} distinct vegetation regions indicates active urban/site greenery.")
    elif cov > 0.0:
        key_findings.append(f"Limited vegetation detected ({cov:.1f}% of valid pixels), with {metrics['non_vegetation_coverage_pct']:.1f}% non-vegetation.")
        concerns.append(f"Low vegetation coverage ({cov:.1f}%), below the 30% urban canopy benchmark.")
    else:
        key_findings.append("No vegetation regions met the segmentation thresholds in this image.")
        concerns.append("0.0% vegetation coverage detected.")

    if cov > 0.0:
        dominant_density = max(("dense", "moderate", "sparse"), key=lambda k: float(density.get(k, 0.0)))
        key_findings.append(
            f"{dominant_density.title()} vegetation accounts for the largest share ({density[dominant_density]:.1f}%) of classified vegetation."
        )
        if float(density.get("dense", 0.0)) >= 50.0:
            positives.append(f"Dense canopy clustering comprises {density['dense']:.1f}% of detected vegetation.")
        elif float(density.get("sparse", 0.0)) >= 50.0:
            concerns.append(f"Sparse vegetation dominates ({density['sparse']:.1f}% of vegetation), suggesting fragmented or thin cover.")

    if instances > 0:
        dominant_quad = max(quadrants, key=lambda q: float(quadrants[q])) if quadrants else None
        if dominant_quad:
            quad_label = dominant_quad.replace("_", " ")
            spatial_obs.append(
                f"Highest vegetation concentration lies in the {quad_label} quadrant ({quadrants[dominant_quad]:.1f}% of vegetation)."
            )
        spatial_obs.append(
            f"Segmented into {instances} canopy/patch regions across {patches} connected components "
            f"(connectivity {structure['patch_connectivity_pct']:.1f}%, fragmentation {frag:.2f})."
        )
        if frag >= 0.6:
            concerns.append(f"High spatial fragmentation (index {frag:.2f} across {patches} disconnected patches).")

    if "LOW_TEXTURE_GREEN_DETECTED" in warnings:
        concerns.append(
            "Large uniform low-texture green surfaces were detected; verify whether painted walls, tarpaulins, or artificial turf are present."
        )
    if "HIGH_SHADOW_OR_LOW_LIGHT" in warnings:
        concerns.append("High shadow/low-light fraction reduces visible-spectrum segmentation certainty.")
    if not is_ndvi and float(health.get("yellowing_stress_pct_of_veg", 0.0)) >= 20.0:
        concerns.append(
            f"Yellowing/chromatic stress proxy affects {health['yellowing_stress_pct_of_veg']:.1f}% of segmented vegetation (RGB estimate)."
        )
    if environmental.get("status") != "unavailable":
        built = environmental.get("built_up_pavement_pct")
        if built is not None and built >= 40.0:
            spatial_obs.append(f"Built-up/pavement surfaces occupy an estimated {built:.1f}% of valid pixels.")

    if is_ndvi:
        limitations.append("True NDVI reflects Red/NIR contrast only; species, height, and disease causes require ground checks.")
        next_steps.append("Compare multi-date GeoTIFF captures to track seasonal NDVI change.")
    else:
        limitations.append("RGB imagery produces proxy indices only; true NDVI and biochemical chlorophyll require NIR sensors.")
        limitations.append("Segmented region counts reflect visual canopy patches, not biological plant counts.")
        next_steps.append("Inspect the Confidence and Non-Vegetation tabs to rule out painted surfaces or deep shadows.")
        if cov < 30.0:
            next_steps.append("Evaluate soil/built-up zones in the Environmental tab for potential planting opportunities.")

    summary = " ".join(key_findings[:2])
    return {
        "summary": summary,
        "key_findings": key_findings,
        "positive_observations": positives,
        "potential_concerns": concerns,
        "spatial_observations": spatial_obs,
        "data_limitations": limitations,
        "recommended_next_steps": next_steps,
    }


def run_rgb_intelligence(
    rgb: np.ndarray,
    normalized_rgb: np.ndarray,
    baseline_mask: np.ndarray,
    config: dict[str, Any],
    ml_prediction: Any = None,
) -> tuple[dict[str, Any], IntelligenceArtifacts]:
    """Run full modular RGB segmentation, metrics, spatial, health, and environmental analysis."""
    indices = compute_rgb_vegetation_indices(rgb, normalized_rgb)
    illum = compute_illumination_profile(rgb)
    valid = np.ones(rgb.shape[:2], dtype=bool)

    hybrid = segment_vegetation_hybrid(rgb, indices, baseline_mask, config)
    warnings = list(hybrid.warnings)

    if ml_prediction is not None:
        class_map = np.asarray(ml_prediction.class_map, dtype=np.uint8)
        vegetation_mask = np.asarray(ml_prediction.vegetation_mask, dtype=bool)
        confidence_map = np.max(np.asarray(ml_prediction.class_probabilities, dtype=np.float32), axis=2)
    else:
        class_map = hybrid.class_map
        vegetation_mask = hybrid.vegetation_mask
        confidence_map = hybrid.confidence_map

    density_res = compute_density_analysis(vegetation_mask, valid, class_map=class_map)
    health = compute_rgb_health_indicators(rgb, indices, vegetation_mask, class_map, valid)
    spatial = separate_vegetation_instances(vegetation_mask, class_map, confidence_map, valid)
    environmental = classify_non_vegetation(rgb, indices, vegetation_mask, valid)

    env_summary: dict[str, Any] = {
        "status": environmental.status,
        **environmental.shares_of_valid_pct,
        "green_to_built_up_ratio": environmental.green_to_built_up_ratio,
        "limitations": "RGB surface classes are visual heuristics and may confuse sky, vehicles, or facades.",
    }
    density_detail = {
        "within_vegetation_pct": density_res.within_vegetation_pct,
        "of_valid_pixels_pct": density_res.of_valid_pixels_pct,
        "mean_local_density": density_res.mean_local_density,
        "methodology": density_res.methodology,
    }
    confidence_summary = {
        "mean_confidence": round(float(confidence_map.mean()), 3),
        "vegetation_mean_confidence": round(float(confidence_map[vegetation_mask].mean()), 3) if np.any(vegetation_mask) else 0.0,
        "low_confidence_pixel_pct": round(float(np.mean(confidence_map < 0.60) * 100.0), 1),
        "uniform_green_suspect_pct": hybrid.uniform_green_pct,
    }
    if ml_prediction is not None:
        # Preserve ML density class summary cleanly while using consistent spatial density for metrics
        _ = _ml_density_classes(class_map)

    extra = {
        "illumination": illum,
        "density_detail": density_detail,
        "health": health,
        "structure": spatial.metrics,
        "regions": spatial.regions,
        "environmental": env_summary,
        "confidence": confidence_summary,
        "indices_summary": {
            "exg_mean": round(float(indices.exg[vegetation_mask].mean()), 4) if np.any(vegetation_mask) else 0.0,
            "exgr_mean": round(float(indices.exgr[vegetation_mask].mean()), 4) if np.any(vegetation_mask) else 0.0,
            "vari_mean": round(float(indices.vari[vegetation_mask].mean()), 4) if np.any(vegetation_mask) else 0.0,
            "gli_mean": round(float(indices.gli[vegetation_mask].mean()), 4) if np.any(vegetation_mask) else 0.0,
        },
        "validation_status": "unvalidated_no_ground_truth" if ml_prediction is None else "ml_accepted_artifact",
    }
    artifacts = IntelligenceArtifacts(
        vegetation_mask=vegetation_mask,
        class_map=class_map,
        instance_map=spatial.instance_map,
        local_density_map=density_res.local_density_map,
        confidence_map=confidence_map,
        non_veg_map=environmental.non_veg_map,
        regions=spatial.regions,
        warnings=tuple(warnings),
    )
    return extra, artifacts


def run_multispectral_intelligence(
    preview_rgb: np.ndarray,
    ndvi_map: np.ndarray,
    vegetation_mask: np.ndarray,
    valid_mask: np.ndarray,
    pixel_area_m2: float | None = None,
) -> tuple[dict[str, Any], IntelligenceArtifacts]:
    """Run modular multispectral NDVI density, health, spatial structure, and confidence analysis."""
    veg = np.asarray(vegetation_mask, dtype=bool) & np.asarray(valid_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)

    class_map = np.zeros(ndvi_map.shape, dtype=np.uint8)
    finite_ndvi = np.nan_to_num(ndvi_map, nan=0.0)
    class_map[veg & (finite_ndvi >= 0.55)] = 1
    class_map[veg & (finite_ndvi >= 0.30) & (finite_ndvi < 0.55)] = 2
    class_map[veg & (finite_ndvi < 0.30)] = 3

    # Confidence from distance to NDVI threshold (0.20)
    confidence_map = np.where(
        valid,
        np.clip(0.55 + np.abs(finite_ndvi - 0.20) * 0.9, 0.35, 0.99),
        0.0,
    ).astype(np.float32)

    density_res = compute_density_analysis(veg, valid, spectral_index=ndvi_map)
    health = compute_multispectral_health_indicators(ndvi_map, veg, valid)
    spatial = separate_vegetation_instances(veg, class_map, confidence_map, valid, pixel_area_m2=pixel_area_m2)
    env_summary = summarize_multispectral_environmental(valid, veg)
    non_veg_map = np.where(veg, 0, np.where(valid, 5, 4)).astype(np.uint8)

    extra = {
        "density_detail": {
            "within_vegetation_pct": density_res.within_vegetation_pct,
            "of_valid_pixels_pct": density_res.of_valid_pixels_pct,
            "mean_local_density": density_res.mean_local_density,
            "methodology": density_res.methodology,
        },
        "health": health,
        "structure": spatial.metrics,
        "regions": spatial.regions,
        "environmental": env_summary,
        "confidence": {
            "mean_confidence": round(float(confidence_map[valid].mean()), 3) if np.any(valid) else 0.0,
            "vegetation_mean_confidence": round(float(confidence_map[veg].mean()), 3) if np.any(veg) else 0.0,
            "low_confidence_pixel_pct": round(float(np.mean(confidence_map[valid] < 0.60) * 100.0), 1) if np.any(valid) else 0.0,
        },
        "validation_status": "true_ndvi_spectral_ratio",
    }
    artifacts = IntelligenceArtifacts(
        vegetation_mask=veg,
        class_map=class_map,
        instance_map=spatial.instance_map,
        local_density_map=density_res.local_density_map,
        confidence_map=confidence_map,
        non_veg_map=non_veg_map,
        regions=spatial.regions,
        warnings=(),
    )
    return extra, artifacts


__all__ = [
    "IntelligenceArtifacts",
    "build_metric_catalog",
    "generate_ai_insights",
    "run_multispectral_intelligence",
    "run_rgb_intelligence",
]
