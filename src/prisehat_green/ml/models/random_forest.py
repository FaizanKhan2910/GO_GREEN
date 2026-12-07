"""Random Forest pixel classifier with validated artifact metadata."""

import json
import math
import threading
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier

from ..feature_extractor import FEATURE_NAMES

ARTIFACT_SCHEMA = 1
_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, float, float], tuple[RandomForestClassifier, dict[str, Any]]] = {}


def clear_model_cache() -> None:
    """Clear the in-memory cached Random Forest models."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def create_classifier(
    n_estimators: int = 250,
    max_depth: int | None = 24,
    min_samples_leaf: int = 2,
    random_seed: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """Build the deterministic, class-balanced RF used by the training command."""
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, class_weight="balanced_subsample",
        random_state=random_seed, n_jobs=n_jobs,
    )


def save_artifact(model: RandomForestClassifier, model_path: str | Path,
                  metadata: dict[str, Any]) -> Path:
    """Persist classifier and adjacent JSON metadata; never marks acceptance implicitly."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    document = {
        "artifact_schema": ARTIFACT_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "class_ids": [0, 1, 2, 3],
        "accepted": False,
        **metadata,
    }
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps(document, indent=2, sort_keys=True), encoding="utf-8"
    )
    return path


def load_accepted_artifact(model_path: str | Path) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Load an artifact only if schema, features, and acceptance evidence are compatible."""
    path = Path(model_path)
    metadata_path = path.with_suffix(path.suffix + ".json")
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"ML artifact or metadata is missing: {path}")
    cache_key = (str(path.resolve()), path.stat().st_mtime, metadata_path.stat().st_mtime)
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("ML artifact metadata must be a JSON object")
    if metadata.get("artifact_schema") != ARTIFACT_SCHEMA:
        raise ValueError("Unsupported ML artifact schema")
    if metadata.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("ML artifact feature ordering does not match this version")
    if metadata.get("accepted") is not True:
        raise ValueError("ML artifact has not passed the held-out acceptance policy")
    acceptance = metadata.get("acceptance")
    test_metrics = metadata.get("test_metrics")
    if not isinstance(acceptance, dict) or not isinstance(test_metrics, dict):
        raise ValueError("ML artifact is missing held-out acceptance evidence")
    if acceptance.get("accepted") is not True:
        raise ValueError("ML artifact acceptance report is not approved")
    try:
        minimum_iou = float(acceptance.get("minimum_mean_iou", 1.0))
        maximum_coverage_error = float(acceptance.get("maximum_coverage_error_pp", 0.0))
        maximum_scene_regression = float(
            acceptance.get("maximum_scene_iou_regression_pp", 0.0)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("ML artifact acceptance thresholds are invalid") from exc
    if (
        not math.isfinite(minimum_iou)
        or not math.isfinite(maximum_coverage_error)
        or not math.isfinite(maximum_scene_regression)
        or not 0.80 <= minimum_iou <= 1.0
        or not 0 <= maximum_coverage_error <= 5.0
        or not 0 <= maximum_scene_regression <= 0.05
    ):
        raise ValueError("ML artifact acceptance policy is weaker than the required thresholds")
    scene_comparison = test_metrics.get("scene_comparison", {})
    if not isinstance(scene_comparison, dict):
        raise ValueError("ML artifact scene comparison is invalid")
    try:
        test_iou = float(test_metrics.get("mean_iou", 0.0))
        test_coverage_error = float(
            test_metrics.get("mean_per_image_coverage_error_pp", float("inf"))
        )
        scene_regressions = [
            float(row.get("regression_pp", float("inf")))
            for row in scene_comparison.values()
            if isinstance(row, dict)
        ]
    except (TypeError, ValueError) as exc:
        raise ValueError("ML artifact held-out metrics are invalid") from exc
    if (
        len(scene_regressions) != len(scene_comparison)
        or not scene_comparison
        or not math.isfinite(test_iou)
        or not math.isfinite(test_coverage_error)
        or not minimum_iou <= test_iou <= 1.0
        or test_coverage_error > maximum_coverage_error
        or not test_metrics.get("scene_labels_complete", False)
        or any(value > maximum_scene_regression for value in scene_regressions)
    ):
        raise ValueError("ML artifact test metrics do not satisfy their declared acceptance policy")
    model = joblib.load(path)
    if not isinstance(model, RandomForestClassifier):
        raise ValueError("ML artifact is not a RandomForestClassifier")
    if tuple(model.classes_.tolist()) != (0, 1, 2, 3):
        raise ValueError("ML artifact must contain all four vegetation classes")
    with _CACHE_LOCK:
        _MODEL_CACHE[cache_key] = (model, metadata)
    return model, metadata
