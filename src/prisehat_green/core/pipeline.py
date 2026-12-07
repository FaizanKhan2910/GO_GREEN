"""Synchronous analysis pipeline connecting core I/O with modular ML intelligence."""

import logging
import pickle
import zipfile
from typing import Any

import numpy as np
import rasterio

from prisehat_green.ml.config import MLConfig
from prisehat_green.ml.inference import (
    build_metric_catalog,
    generate_ai_insights,
    run_multispectral_intelligence,
    run_rgb_intelligence,
)

from .config import load_config
from .indices import ndvi, normalize_illumination, rgb_indices
from .io import load_rgb
from .metrics import calculate_metrics
from .score import score_coverage, score_label
from .segment import ndvi_mask, remove_small_components, rgb_mask

LOGGER = logging.getLogger(__name__)


def _preview_band(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Scale any numeric raster band safely to uint8 [0, 255] for visualization."""
    vals = band.astype(np.float32)
    finite = vals[valid & np.isfinite(vals)]
    if finite.size == 0:
        return np.zeros(band.shape, dtype=np.uint8)
    lo = float(np.percentile(finite, 2))
    hi = float(np.percentile(finite, 98))
    if hi <= lo:
        hi = float(finite.max())
        lo = float(finite.min())
    if hi <= lo:
        return np.zeros(band.shape, dtype=np.uint8)
    scaled = np.clip((vals - lo) / (hi - lo), 0.0, 1.0) * 255.0
    scaled = np.where(valid, scaled, 0.0)
    return scaled.astype(np.uint8)


def analyse_rgb(
    data: bytes,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray, np.ndarray]:
    """Run the upgraded hybrid RGB vegetation intelligence pipeline."""
    cfg = config or load_config()
    processing = cfg["processing"]
    rgb, dimensions, exif = load_rgb(data, processing["max_side_px"], processing["min_side_px"])
    normalized_rgb = (
        normalize_illumination(rgb.astype(np.float32) / 255.0)
        if processing["normalize_illumination"]
        else (rgb.astype(np.float32) / 255.0)
    )
    exg, gli, vari = rgb_indices(rgb, processing["normalize_illumination"])
    baseline_mask = rgb_mask(rgb, exg, gli, cfg)

    ml_settings = MLConfig.from_mapping(cfg.get("ml"))
    ml_prediction = None
    warnings: list[str] = []
    if ml_settings.enabled:
        from prisehat_green.ml.predict import predict_with_artifact

        try:
            ml_prediction = predict_with_artifact(rgb, ml_settings.model_path, ml_settings)
        except (
            FileNotFoundError, OSError, ValueError, ImportError, EOFError,
            pickle.PickleError, zipfile.BadZipFile,
        ) as exc:
            LOGGER.warning("ML vegetation classifier unavailable; using hybrid CV pipeline: %s", exc)
            warnings.append("ML_MODEL_FALLBACK")

    extra, artifacts = run_rgb_intelligence(
        rgb, normalized_rgb, baseline_mask, cfg, ml_prediction=ml_prediction,
    )
    warnings.extend(artifacts.warnings)

    valid = np.ones(artifacts.vegetation_mask.shape, dtype=bool)
    density = extra["density_detail"]["within_vegetation_pct"]
    metrics = calculate_metrics(exg, artifacts.vegetation_mask, valid, density)
    score_val = score_coverage(metrics["coverage_pct"], cfg["score"]["full_score_coverage_pct"])
    score_info = {"value": score_val, "label": score_label(metrics["coverage_pct"], cfg["score"]["labels"])}

    if ml_prediction is not None:
        method = {
            "sensor_type": "rgb",
            "index": "ML class probabilities",
            "label": "Vegetation classifier (ML, RGB)",
            "model_version": ml_prediction.model_version,
            "is_true_ndvi": False,
        }
        baseline_coverage = float(np.mean(baseline_mask) * 100.0)
        ml_coverage = float(np.mean(artifacts.vegetation_mask) * 100.0)
        if abs(ml_coverage - baseline_coverage) > 15.0:
            LOGGER.warning(
                "Accepted ML and Tier 1 baseline coverage differ by %.1f percentage points",
                abs(ml_coverage - baseline_coverage),
            )
            warnings.append("ML_BASELINE_COVERAGE_REVIEW")
    else:
        method = {
            "sensor_type": "rgb",
            "index": "SLIC+ExG+ExGR+LAB+HSV",
            "label": "Vegetation Index (RGB proxy)",
            "model_version": "hybrid-cv-2.0",
            "is_true_ndvi": False,
        }

    insights = generate_ai_insights(
        metrics, method, extra["health"], extra["structure"], extra["environmental"], warnings,
    )
    metric_catalog = build_metric_catalog(
        metrics, method, extra["density_detail"], extra["health"], extra["structure"], extra["environmental"],
    )

    result: dict[str, Any] = {
        "method": method,
        "image": dimensions,
        "exif_location": exif,
        "metrics": metrics,
        "score": score_info,
        "vari": vari,
        "warnings": warnings,
        "illumination": extra["illumination"],
        "density_detail": extra["density_detail"],
        "health": extra["health"],
        "structure": extra["structure"],
        "regions": extra["regions"],
        "environmental": extra["environmental"],
        "confidence": extra["confidence"],
        "indices_summary": extra["indices_summary"],
        "validation_status": extra["validation_status"],
        "insights": insights,
        "metric_catalog": metric_catalog,
        "artifacts": artifacts,
    }
    if ml_prediction is not None:
        result.update({
            "ml_prediction": ml_prediction,
            "ml": {
                "model_version": ml_prediction.model_version,
                "method": ml_prediction.method,
                "confidence": ml_prediction.confidence,
                "class_distribution_pct": {
                    "non_vegetation": round(float(np.mean(ml_prediction.class_map == 0) * 100.0), 1),
                    "healthy_vegetation": round(float(np.mean(ml_prediction.class_map == 1) * 100.0), 1),
                    "sparse_vegetation": round(float(np.mean(ml_prediction.class_map == 2) * 100.0), 1),
                    "dry_vegetation": round(float(np.mean(ml_prediction.class_map == 3) * 100.0), 1),
                },
            },
            "probability_heatmap": ml_prediction.vegetation_probability,
        })
    return rgb, result, exg, artifacts.vegetation_mask


def analyse_multispectral(
    data: bytes,
    red_band: int = 3,
    nir_band: int = 4,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray, np.ndarray]:
    """Run the true NDVI analysis path for a multispectral GeoTIFF."""
    cfg = config or load_config()
    with rasterio.MemoryFile(data) as memory:
        with memory.open() as src:
            if red_band > src.count or nir_band > src.count:
                from .validate import ValidationError
                raise ValidationError("BAND_MISSING", "Requested red or NIR band is missing")
            red_raw = src.read(red_band)
            nir_raw = src.read(nir_band)
            nodata = src.nodata
            red_f = red_raw.astype(np.float32)
            nir_f = nir_raw.astype(np.float32)
            valid = np.isfinite(red_f) & np.isfinite(nir_f)
            if nodata is not None:
                valid &= (red_f != nodata) & (nir_f != nodata)

            red = _reflectance(red_raw, red_raw.dtype)
            nir = _reflectance(nir_raw, nir_raw.dtype)
            valid &= np.isfinite(red) & np.isfinite(nir)
            index = ndvi(red, nir)
            valid &= np.isfinite(index)

            threshold = cfg["ndvi"]["veg_threshold"]
            mask = ndvi_mask(index, threshold)
            mask_u8 = remove_small_components(mask.astype(np.uint8) * 255, cfg["rgb"]["min_component_pct"])
            mask = mask_u8 > 0

            area = None
            pixel_area_m2: float | None = None
            if src.crs and src.crs.is_projected:
                transform = src.transform
                pixel_area_m2 = float(abs(transform.a * transform.e))
                green_area = float(np.count_nonzero(mask & valid) * pixel_area_m2)
                total_area = float(valid.sum() * pixel_area_m2)
                area = {"green_area_m2": round(green_area, 2), "total_area_m2": round(total_area, 2)}

            # Properly normalize 16-bit / float preview bands instead of wrapping modulo 256
            if src.count >= 3:
                b_r = _preview_band(src.read(red_band), valid)
                b_g = _preview_band(src.read(2), valid)
                b_b = _preview_band(src.read(1), valid)
                preview_rgb = np.stack((b_r, b_g, b_b), axis=-1)
            elif src.count >= 1:
                gray = _preview_band(src.read(1), valid)
                preview_rgb = np.repeat(gray[..., None], 3, axis=2)
            else:
                preview_rgb = np.zeros((src.height, src.width, 3), dtype=np.uint8)

            extra, artifacts = run_multispectral_intelligence(
                preview_rgb, index, mask, valid, pixel_area_m2=pixel_area_m2,
            )
            density = extra["density_detail"]["within_vegetation_pct"]
            metrics = calculate_metrics(index, mask, valid, density, area)
            score_val = score_coverage(metrics["coverage_pct"], cfg["score"]["full_score_coverage_pct"])
            method = {
                "sensor_type": "multispectral",
                "index": "NDVI",
                "label": "NDVI",
                "model_version": "ndvi-spatial-2.0",
                "is_true_ndvi": True,
            }
            warnings: list[str] = []
            insights = generate_ai_insights(
                metrics, method, extra["health"], extra["structure"], extra["environmental"], warnings,
            )
            metric_catalog = build_metric_catalog(
                metrics, method, extra["density_detail"], extra["health"], extra["structure"], extra["environmental"],
            )
            result = {
                "method": method,
                "image": {
                    "original_width": src.width, "original_height": src.height,
                    "processed_width": src.width, "processed_height": src.height,
                },
                "exif_location": None,
                "metrics": metrics,
                "score": {"value": score_val, "label": score_label(metrics["coverage_pct"], cfg["score"]["labels"])},
                "warnings": warnings,
                "density_detail": extra["density_detail"],
                "health": extra["health"],
                "structure": extra["structure"],
                "regions": extra["regions"],
                "environmental": extra["environmental"],
                "confidence": extra["confidence"],
                "validation_status": extra["validation_status"],
                "insights": insights,
                "metric_catalog": metric_catalog,
                "artifacts": artifacts,
            }
            return preview_rgb, result, index, mask


def _reflectance(band: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    """Scale a raster band to reflectance."""
    values = band.astype(np.float32)
    finite = values[np.isfinite(values)]
    if np.issubdtype(dtype, np.integer):
        maximum = float(finite.max()) if finite.size else 0.0
        if maximum > 1.5:
            if maximum <= 10000:
                return values / 10000.0
            return values / float(np.iinfo(dtype).max)
        return values
    if finite.size and float(finite.max()) > 1.5:
        return values / float(finite.max())
    return values
