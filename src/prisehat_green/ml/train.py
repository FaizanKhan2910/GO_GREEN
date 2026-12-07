"""Reproducible, image-split Random Forest training and held-out acceptance."""

import argparse
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from prisehat_green.core.config import load_config as load_pipeline_config
from prisehat_green.core.indices import rgb_indices
from prisehat_green.core.segment import rgb_mask

from .config import MLConfig
from .dataset import DatasetSplit, ImageMaskPair, discover_pairs, load_pair, split_by_image
from .feature_extractor import FEATURE_NAMES, iter_feature_tiles
from .metrics import binary_iou, segmentation_metrics
from .models.random_forest import create_classifier, save_artifact
from .predict import predict_rgb

LOGGER = logging.getLogger(__name__)


def _sample_training_pixels(
    pairs: tuple[ImageMaskPair, ...], settings: MLConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Take deterministic per-image, per-class pixel samples without storing full features."""
    feature_rows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    rng = np.random.default_rng(settings.random_seed)
    class_population = np.zeros(4, dtype=np.int64)
    class_sample_counts = np.zeros(4, dtype=np.int64)
    for image_number, pair in enumerate(pairs):
        sample = load_pair(
            pair, settings.max_side_px, settings.gray_world_white_balance,
        )
        class_ids, counts = np.unique(sample.mask[sample.mask != 255], return_counts=True)
        class_population[class_ids.astype(np.int64)] += counts
        present = [int(class_id) for class_id in class_ids if class_id in (0, 1, 2, 3)]
        per_class_limit = max(1, settings.max_pixels_per_image // len(present))
        chosen_parts: list[np.ndarray] = []
        for class_id in present:
            candidates = np.flatnonzero(sample.mask.ravel() == class_id)
            take = min(per_class_limit, len(candidates))
            chosen_parts.append(rng.choice(candidates, take, replace=False))
            class_sample_counts[class_id] += take
        chosen = np.sort(np.concatenate(chosen_parts))
        chosen_rows, chosen_cols = np.divmod(chosen, sample.mask.shape[1])
        image_features: list[np.ndarray] = []
        image_labels: list[np.ndarray] = []
        for start, end, feature_tile in iter_feature_tiles(sample.rgb, settings.tile_rows):
            in_tile = (chosen_rows >= start) & (chosen_rows < end)
            if not np.any(in_tile):
                continue
            row_indices = chosen_rows[in_tile] - start
            col_indices = chosen_cols[in_tile]
            image_features.append(feature_tile[row_indices, col_indices])
            image_labels.append(sample.mask.ravel()[chosen[in_tile]])
        feature_rows.extend(image_features)
        labels.extend(image_labels)
        LOGGER.info("Sampled image %d/%d (%s)", image_number + 1, len(pairs), pair.image_path.name)

    missing = [class_id for class_id in range(4) if class_population[class_id] == 0]
    if missing:
        raise ValueError(f"Training split is missing required classes: {missing}")
    if any(count == 0 for count in class_sample_counts):
        raise ValueError("No training pixels could be sampled for every class")
    LOGGER.info("Training class pixel counts: %s", class_sample_counts.tolist())
    return np.concatenate(feature_rows).astype(np.float32), np.concatenate(labels).astype(np.uint8)


def _predict_baseline(rgb: np.ndarray, pipeline_config: dict[str, Any]) -> np.ndarray:
    exg, gli, _ = rgb_indices(rgb, pipeline_config["processing"]["normalize_illumination"])
    return rgb_mask(rgb, exg, gli, pipeline_config)


def evaluate_holdout(
    model: RandomForestClassifier, pairs: tuple[ImageMaskPair, ...],
    settings: MLConfig, pipeline_config: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate only held-out images and compare scene-group vegetation IoU to baseline."""
    if not pairs:
        raise ValueError("The held-out test split is empty")
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    scene_values: dict[str, dict[str, list[float]]] = {}
    coverage_differences: list[float] = []
    coverage_comparison: list[dict[str, Any]] = []
    for pair in pairs:
        sample = load_pair(
            pair, settings.max_side_px, settings.gray_world_white_balance,
        )
        prediction = predict_rgb(sample.rgb, model, settings)
        valid = sample.mask != 255
        truths.append(sample.mask[valid])
        predictions.append(prediction.class_map[valid])
        ml_iou = binary_iou(sample.mask, prediction.vegetation_mask)
        baseline_mask = _predict_baseline(sample.rgb, pipeline_config)
        baseline_iou = binary_iou(sample.mask, baseline_mask)
        if pair.scene_type:
            group = scene_values.setdefault(pair.scene_type, {"ml_iou": [], "baseline_iou": []})
            group["ml_iou"].append(ml_iou)
            group["baseline_iou"].append(baseline_iou)
        true_coverage = float(np.mean(np.isin(sample.mask[valid], (1, 2, 3))) * 100.0)
        ml_coverage = float(np.mean(prediction.vegetation_mask[valid]) * 100.0)
        baseline_coverage = float(np.mean(baseline_mask[valid]) * 100.0)
        coverage_differences.append(abs(ml_coverage - true_coverage))
        coverage_comparison.append({
            "image": pair.image_path.name,
            "ml_coverage_pct": ml_coverage,
            "baseline_coverage_pct": baseline_coverage,
            "coverage_gap_pp": abs(ml_coverage - baseline_coverage),
        })
        LOGGER.info(
            "Held-out image %s: ML coverage error %.2f pp; ML/baseline coverage gap %.2f pp",
            pair.image_path.name, abs(ml_coverage - true_coverage),
            abs(ml_coverage - baseline_coverage),
        )

    metrics = segmentation_metrics(np.concatenate(truths), np.concatenate(predictions))
    scene_comparison = {
        scene: {
            "ml_vegetation_iou": float(np.mean(values["ml_iou"])),
            "baseline_vegetation_iou": float(np.mean(values["baseline_iou"])),
            "regression_pp": float(np.mean(values["baseline_iou"]) - np.mean(values["ml_iou"])),
        }
        for scene, values in sorted(scene_values.items())
    }
    return {
        **metrics,
        "mean_per_image_coverage_error_pp": float(np.mean(coverage_differences)),
        "scene_comparison": scene_comparison,
        "scene_labels_complete": bool(scene_comparison) and all(pair.scene_type for pair in pairs),
        "coverage_comparison": coverage_comparison,
    }


def train_model(dataset_root: str | Path, model_path: str | Path,
                config: MLConfig | None = None) -> dict[str, Any]:
    """Train on image-level training split, select via validation, accept on test only."""
    settings = config or MLConfig()
    random.seed(settings.random_seed)
    np.random.seed(settings.random_seed)
    pairs, dataset_version = discover_pairs(dataset_root)
    split: DatasetSplit = split_by_image(pairs, settings)
    LOGGER.info(
        "Dataset %s (%s images): %d train, %d validation, %d held-out test",
        dataset_version, len(pairs), len(split.train), len(split.validation), len(split.test),
    )
    train_features, train_labels = _sample_training_pixels(split.train, settings)
    model = create_classifier(
        settings.n_estimators, settings.max_depth, settings.min_samples_leaf,
        settings.random_seed, settings.n_jobs,
    )
    model.fit(train_features, train_labels)
    if tuple(model.classes_.tolist()) != (0, 1, 2, 3):
        raise ValueError("The training split must contain labeled pixels for all four classes")

    # Validation is diagnostic and may guide configuration; it is never used for fit.
    validation = evaluate_holdout(
        model, split.validation, settings, load_pipeline_config(),
    )
    test = evaluate_holdout(model, split.test, settings, load_pipeline_config())
    scene_ok = bool(test["scene_labels_complete"]) and all(
        item["regression_pp"] <= settings.maximum_scene_iou_regression_pp
        for item in test["scene_comparison"].values()
    )
    coverage_error = float(test["mean_per_image_coverage_error_pp"])
    accepted = (
        float(test["mean_iou"]) >= settings.minimum_test_mean_iou
        and coverage_error <= settings.maximum_coverage_error_pp
        and scene_ok
    )
    gaps_over_15 = [
        item["image"] for item in test["coverage_comparison"]
        if item["coverage_gap_pp"] > 15.0
    ]
    report = {
        "model_version": datetime.now(timezone.utc).strftime("rf-%Y%m%dT%H%M%SZ"),
        "dataset_version": dataset_version,
        "random_seed": settings.random_seed,
        "split": {
            "train": [str(pair.image_path) for pair in split.train],
            "validation": [str(pair.image_path) for pair in split.validation],
            "test": [str(pair.image_path) for pair in split.test],
        },
        "feature_names": list(FEATURE_NAMES),
        "training": {
            "n_estimators": settings.n_estimators,
            "max_depth": settings.max_depth,
            "min_samples_leaf": settings.min_samples_leaf,
            "sampled_pixels": int(len(train_labels)),
        },
        "validation_metrics": validation,
        "test_metrics": test,
        "acceptance": {
            "accepted": accepted,
            "minimum_mean_iou": settings.minimum_test_mean_iou,
            "maximum_coverage_error_pp": settings.maximum_coverage_error_pp,
            "maximum_scene_iou_regression_pp": settings.maximum_scene_iou_regression_pp,
            "reasons": _acceptance_reasons(test, settings),
            "review_warning": (
                "ML and baseline vegetation coverage differ by more than 15 percentage points "
                "on one or more held-out scenes."
                if gaps_over_15 else None
            ),
        },
    }
    artifact_metadata = {
        **report,
        "accepted": accepted,
        "metrics": test,
    }
    save_artifact(model, model_path, artifact_metadata)
    report_path = Path(model_path).with_suffix(Path(model_path).suffix + ".evaluation.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    LOGGER.info("Model artifact saved to %s; accepted=%s", model_path, accepted)
    return report


def _acceptance_reasons(test: dict[str, Any], settings: MLConfig) -> list[str]:
    reasons: list[str] = []
    if test["mean_iou"] < settings.minimum_test_mean_iou:
        reasons.append("Held-out mean IoU is below the required threshold")
    if test["mean_per_image_coverage_error_pp"] > settings.maximum_coverage_error_pp:
        reasons.append("Held-out mean coverage error exceeds the allowed percentage points")
    if not test["scene_labels_complete"]:
        reasons.append("Every held-out image needs a representative scene-type label")
    if any(item["regression_pp"] > settings.maximum_scene_iou_regression_pp
           for item in test["scene_comparison"].values()):
        reasons.append("A held-out scene type regressed against the Tier 1 baseline")
    return reasons


def main() -> None:
    """CLI entry point: python -m prisehat_green.ml.train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/vegetation")
    parser.add_argument("--model", default="src/prisehat_green/ml/weights/random_forest.joblib")
    parser.add_argument("--config", help="JSON file of MLConfig values")
    args = parser.parse_args()
    settings = MLConfig.from_mapping(
        json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(json.dumps(train_model(args.dataset, args.model, settings), indent=2))


if __name__ == "__main__":
    main()
