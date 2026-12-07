"""Memory-conscious Random Forest inference for RGB vegetation imagery."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from . import METHOD_IDENTIFIER
from .config import MLConfig
from .feature_extractor import iter_feature_tiles
from .models.random_forest import load_accepted_artifact
from .postprocessing import density_classes, postprocess_classes


@dataclass(frozen=True)
class Prediction:
    """Full-resolution multiclass prediction and confidence products."""

    class_map: np.ndarray
    class_probabilities: np.ndarray
    vegetation_probability: np.ndarray
    vegetation_mask: np.ndarray
    density: np.ndarray
    confidence: dict[str, float]
    model_version: str
    method: str = METHOD_IDENTIFIER


def predict_rgb(rgb: np.ndarray, model: RandomForestClassifier,
                config: MLConfig | None = None,
                model_version: str = "unversioned") -> Prediction:
    """Predict all four classes and per-class probabilities at input resolution."""
    settings = config or MLConfig()
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("RGB image must be a non-empty HxWx3 array")
    if tuple(model.classes_.tolist()) != (0, 1, 2, 3):
        raise ValueError("Classifier must be trained with all four class IDs 0..3")
    height, width = image.shape[:2]
    class_map = np.zeros((height, width), dtype=np.uint8)
    probabilities = np.empty((height, width, 4), dtype=np.float32)
    confidence_values: list[np.ndarray] = []
    for start, end, features in iter_feature_tiles(image, settings.tile_rows):
        flat = features.reshape(-1, features.shape[-1])
        tile_probabilities = np.zeros((len(flat), 4), dtype=np.float32)
        raw_probabilities = model.predict_proba(flat)
        tile_probabilities[:, model.classes_.astype(np.int64)] = raw_probabilities
        predicted = np.argmax(tile_probabilities, axis=1)
        tile_map = predicted.astype(np.uint8).reshape(end - start, width)
        class_map[start:end] = tile_map
        probabilities[start:end] = tile_probabilities.reshape(end - start, width, 4)
        confidence_values.append(np.max(tile_probabilities, axis=1))
    class_map = postprocess_classes(
        class_map, settings.morphology_open_kernel, settings.morphology_close_kernel,
        settings.minimum_component_pixels,
    )
    vegetation_probability = probabilities[:, :, 1:].sum(axis=2)
    maximum_confidence = np.concatenate(confidence_values) if confidence_values else np.array([0.0])
    return Prediction(
        class_map=class_map,
        class_probabilities=probabilities,
        vegetation_probability=vegetation_probability,
        vegetation_mask=np.isin(class_map, (1, 2, 3)),
        density=density_classes(class_map),
        confidence={
            "mean_max_class_probability": float(maximum_confidence.mean()),
            "low_confidence_pixel_pct": float(np.mean(maximum_confidence < 0.6) * 100.0),
        },
        model_version=model_version,
    )


def predict_with_artifact(rgb: np.ndarray, model_path: str | Path,
                          config: MLConfig | None = None) -> Prediction:
    """Predict only from an artifact whose held-out acceptance metadata is valid."""
    model, metadata = load_accepted_artifact(model_path)
    return predict_rgb(rgb, model, config, str(metadata.get("model_version", "unversioned")))
