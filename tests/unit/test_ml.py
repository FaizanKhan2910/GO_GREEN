import json
from io import BytesIO

import joblib
import numpy as np
import pytest
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from prisehat_green.core.render import (
    render_heatmap,
    render_heatmap_legend,
    render_legend,
    render_multiclass,
)
from prisehat_green.core.config import load_config
from prisehat_green.core.pipeline import analyse_rgb
from prisehat_green.ml import CLASS_NAMES
from prisehat_green.ml.config import MLConfig
from prisehat_green.ml.dataset import (
    discover_pairs,
    load_pair,
    split_by_image,
)
from prisehat_green.ml.feature_extractor import FEATURE_NAMES, extract_feature_tile, iter_feature_tiles
from prisehat_green.ml.metrics import segmentation_metrics
from prisehat_green.ml.models.random_forest import load_accepted_artifact, save_artifact
from prisehat_green.ml.postprocessing import density_classes, postprocess_classes
from prisehat_green.ml.predict import Prediction, predict_rgb
from prisehat_green.ml.preprocessing import (
    gray_world_balance,
    preprocess_pair,
    preprocess_rgb,
    resize_mask,
)
from prisehat_green.ml.train import train_model
from prisehat_green.ml.evaluate import evaluate_model
from prisehat_green.ml.validation import validate_dataset
from prisehat_green.report.pdf import build_pdf


def test_rgb_features_are_finite_and_ordered() -> None:
    rgb = np.zeros((12, 14, 3), dtype=np.uint8)
    features = extract_feature_tile(rgb)
    assert features.shape == (12, 14, len(FEATURE_NAMES))
    assert len(FEATURE_NAMES) == 17
    assert np.isfinite(features).all()
    assert np.all(features[:, :, 0:3] == 0)
    tiled = list(iter_feature_tiles(np.full((20, 10, 3), 127, dtype=np.uint8), 7))
    assert [(start, end) for start, end, _ in tiled] == [(0, 7), (7, 14), (14, 20)]
    assert np.concatenate([tile for _, _, tile in tiled]).shape == (20, 10, len(FEATURE_NAMES))


def test_feature_extractor_rejects_nonfinite_rgb() -> None:
    image = np.zeros((2, 2, 3), dtype=np.float32)
    image[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        extract_feature_tile(image)


def test_preprocessing_validation_resize_and_white_balance() -> None:
    rgb = np.full((6, 12, 3), (80, 120, 160), dtype=np.uint8)
    balanced = gray_world_balance(rgb)
    assert balanced.shape == rgb.shape
    prepared = preprocess_rgb(rgb, max_side_px=6)
    assert prepared.shape == (3, 6, 3)
    mask = np.tile(np.array([0, 1, 2, 3, 255, 0, 1, 2, 3, 0, 1, 2], dtype=np.uint8), (6, 1))
    resized_mask = resize_mask(mask, (3, 6))
    pair_rgb, pair_mask = preprocess_pair(rgb, mask, max_side_px=6)
    assert pair_rgb.shape[:2] == pair_mask.shape == resized_mask.shape
    bad = rgb.astype(np.float32)
    bad[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or infinity"):
        preprocess_rgb(bad)
    with pytest.raises(ValueError, match="dimensions differ"):
        preprocess_pair(rgb, mask[:, :-1])


@pytest.mark.parametrize(
    "values",
    [
        {"train_fraction": 0.5},
        {"max_pixels_per_image": 0},
        {"tile_rows": 0},
        {"minimum_test_mean_iou": 0.7},
        {"maximum_coverage_error_pp": 6},
        {"maximum_scene_iou_regression_pp": 0.06},
        {"morphology_open_kernel": 2},
        {"minimum_component_pixels": -1},
    ],
)
def test_ml_config_rejects_invalid_values(values: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        MLConfig.from_mapping(values)


@pytest.mark.parametrize(
    "color",
    [
        (0, 0, 0), (255, 255, 255), (128, 128, 128), (30, 70, 180),
        (30, 180, 30), (80, 140, 50), (25, 100, 25), (30, 160, 30),
    ],
)
def test_common_scene_colors_have_finite_feature_vectors(color: tuple[int, int, int]) -> None:
    """Feature extraction is numerically stable; this does not assert scene accuracy."""
    features = extract_feature_tile(np.full((6, 6, 3), color, dtype=np.uint8))
    assert features.shape == (6, 6, len(FEATURE_NAMES))
    assert np.isfinite(features).all()


def test_postprocessing_keeps_classes_aligned() -> None:
    classes = np.zeros((20, 20), dtype=np.uint8)
    classes[5:15, 5:15] = 1
    classes[8:12, 8:12] = 2
    classes[0, 0] = 3
    cleaned = postprocess_classes(classes, minimum_component_pixels=2)
    assert cleaned[0, 0] == 0
    assert cleaned[9, 9] == 2
    assert set(np.unique(density_classes(cleaned))).issubset({0, 1, 2, 3})


def test_dataset_pair_dimensions_classes_and_split(tmp_path) -> None:
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    for index in range(10):
        Image.fromarray(np.full((8, 9, 3), index * 10, dtype=np.uint8)).save(
            images / f"scene-{index}.png"
        )
        mask = np.tile(np.array([0, 1, 2, 3, 255, 0, 1, 2, 3], dtype=np.uint8), (8, 1))
        Image.fromarray(mask).save(masks / f"scene-{index}.png")
    (tmp_path / "dataset.json").write_text(json.dumps({
        "dataset_version": "fixture",
        "scene_types": {f"scene-{index}": "street" for index in range(10)},
    }))
    pairs, version = discover_pairs(tmp_path)
    assert version == "fixture"
    loaded = load_pair(pairs[0], max_side_px=None)
    assert loaded.rgb.shape[:2] == loaded.mask.shape
    split = split_by_image(pairs, MLConfig())
    assert len(split.train) == 7
    assert len(split.validation) + len(split.test) == 3
    assert not ({p.image_path for p in split.train} & {p.image_path for p in split.test})


def test_dataset_reports_missing_mask_and_mismatched_dimensions(tmp_path) -> None:
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.fromarray(np.zeros((5, 6, 3), dtype=np.uint8)).save(images / "a.png")
    with pytest.raises(ValueError, match="found 0"):
        discover_pairs(tmp_path)
    Image.fromarray(np.zeros((4, 6), dtype=np.uint8)).save(masks / "a.png")
    pairs, _ = discover_pairs(tmp_path)
    with pytest.raises(ValueError, match="dimensions differ"):
        load_pair(pairs[0], max_side_px=None)


def test_dataset_rejects_invalid_class_and_reads_labelme(tmp_path) -> None:
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.fromarray(np.full((8, 8, 3), (30, 180, 30), dtype=np.uint8)).save(images / "invalid.png")
    Image.fromarray(np.full((8, 8), 4, dtype=np.uint8)).save(masks / "invalid.png")
    pairs, _ = discover_pairs(tmp_path)
    with pytest.raises(ValueError, match="Invalid class IDs"):
        load_pair(pairs[0], max_side_px=None)

    (masks / "invalid.png").unlink()
    (images / "invalid.png").rename(images / "labeled.png")
    annotation = {
        "shapes": [{"label": "healthy_vegetation",
                    "points": [[1, 1], [6, 1], [6, 6], [1, 6]]}],
    }
    (masks / "labeled.json").write_text(json.dumps(annotation))
    pairs, _ = discover_pairs(tmp_path)
    sample = load_pair(pairs[0], max_side_px=None)
    assert np.count_nonzero(sample.mask == 1) > 0


def _create_tiny_dataset(root, image_count: int = 10) -> None:
    images, masks = root / "images", root / "masks"
    images.mkdir()
    masks.mkdir()
    colors = np.array([
        [100, 100, 100], [20, 180, 20], [180, 160, 30], [40, 100, 20],
    ], dtype=np.uint8)
    for index in range(image_count):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        mask = np.zeros((16, 16), dtype=np.uint8)
        for class_id, (row, column) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
            image[row:row + 8, column:column + 8] = colors[class_id]
            mask[row:row + 8, column:column + 8] = class_id
        Image.fromarray(image).save(images / f"sample-{index}.png")
        Image.fromarray(mask).save(masks / f"sample-{index}.png")


def test_training_evaluation_and_dataset_validation_workflow(tmp_path) -> None:
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    _create_tiny_dataset(dataset_root)
    summary = validate_dataset(dataset_root, max_side_px=16)
    assert summary["image_count"] == 10
    assert summary["missing_classes"] == []
    assert set(summary["class_pixel_counts"]) == set(CLASS_NAMES)

    artifact = tmp_path / "models" / "rf.joblib"
    config = MLConfig(
        max_pixels_per_image=64, tile_rows=4, max_side_px=16,
        n_estimators=5, max_depth=4, min_samples_leaf=1, n_jobs=1,
    )
    report = train_model(dataset_root, artifact, config)
    assert artifact.is_file()
    assert artifact.with_suffix(".joblib.json").is_file()
    assert artifact.with_suffix(".joblib.evaluation.json").is_file()
    assert report["acceptance"]["accepted"] is False
    assert any("scene-type label" in reason for reason in report["acceptance"]["reasons"])
    with pytest.raises(ValueError, match="not passed"):
        load_accepted_artifact(artifact)
    evaluation = evaluate_model(dataset_root, artifact, config)
    assert evaluation["dataset_version"] == "unversioned"
    assert len(evaluation["test_images"]) > 0


def test_pipeline_falls_back_when_requested_model_is_unavailable() -> None:
    rgb = np.full((96, 96, 3), (25, 170, 35), dtype=np.uint8)
    output = BytesIO()
    Image.fromarray(rgb).save(output, format="PNG")
    config = load_config()
    config["ml"] = {
        "enabled": True,
        "model_path": "/definitely/not/a/real/model.joblib",
    }
    _, result, _, _ = analyse_rgb(output.getvalue(), config)
    assert result["method"]["label"] == "Vegetation Index (RGB proxy)"
    assert result["warnings"] == ["ML_MODEL_FALLBACK"]


def test_pipeline_warns_when_ml_coverage_diverges_from_baseline(tmp_path, monkeypatch) -> None:
    from prisehat_green.ml import predict as predict_module

    config = load_config()
    config["ml"] = {"enabled": True, "model_path": str(tmp_path / "unused.joblib")}
    import prisehat_green.core.pipeline as pipeline_module
    monkeypatch.setattr(pipeline_module, "load_config", lambda: config)
    class_map = np.ones((96, 96), dtype=np.uint8)
    probabilities = np.zeros((96, 96, 4), dtype=np.float32)
    probabilities[:, :, 1] = 1.0
    fake_prediction = Prediction(
        class_map=class_map,
        class_probabilities=probabilities,
        vegetation_probability=np.ones((96, 96), dtype=np.float32),
        vegetation_mask=np.ones((96, 96), dtype=bool),
        density=density_classes(class_map),
        confidence={"mean_max_class_probability": 1.0, "low_confidence_pixel_pct": 0.0},
        model_version="test-fixture",
    )
    monkeypatch.setattr(
        predict_module, "predict_with_artifact", lambda *_args: fake_prediction,
    )
    image = BytesIO()
    Image.fromarray(np.full((96, 96, 3), 128, dtype=np.uint8)).save(image, format="PNG")
    _, result, _, _ = analyse_rgb(image.getvalue())
    assert "ML_BASELINE_COVERAGE_REVIEW" in result["warnings"]


def test_pipeline_formats_ml_result_and_pdf_labels_it(tmp_path, monkeypatch) -> None:
    from prisehat_green.ml import predict as predict_module

    artifact = tmp_path / "not-used.joblib"
    config = load_config()
    config["ml"] = {"enabled": True, "model_path": str(artifact)}
    import prisehat_green.core.pipeline as pipeline_module
    monkeypatch.setattr(pipeline_module, "load_config", lambda: config)
    class_map = np.ones((96, 96), dtype=np.uint8)
    probabilities = np.zeros((96, 96, 4), dtype=np.float32)
    probabilities[:, :, 1] = 1.0
    prediction = Prediction(
        class_map=class_map,
        class_probabilities=probabilities,
        vegetation_probability=np.ones((96, 96), dtype=np.float32),
        vegetation_mask=np.ones((96, 96), dtype=bool),
        density=density_classes(class_map),
        confidence={"mean_max_class_probability": 1.0, "low_confidence_pixel_pct": 0.0},
        model_version="test-fixture",
    )
    monkeypatch.setattr(predict_module, "predict_with_artifact", lambda *_args: prediction)

    image = np.full((96, 96, 3), (20, 180, 20), dtype=np.uint8)
    image_bytes = BytesIO()
    Image.fromarray(image).save(image_bytes, format="PNG")
    rgb, analysis, _, mask = analyse_rgb(image_bytes.getvalue())
    assert analysis["method"]["label"] == "Vegetation classifier (ML, RGB)"
    assert analysis["ml"]["model_version"] == "test-fixture"
    assert analysis["ml_prediction"].class_probabilities.shape == (96, 96, 4)
    assert mask.shape == rgb.shape[:2]

    result = {
        "analysis_id": "ml-test",
        "external_ref": None,
        "method": analysis["method"],
        "image": {"processed_width": 96, "processed_height": 96},
        "location": {},
        "metrics": analysis["metrics"],
        "score": analysis["score"],
        "ml": analysis["ml"],
    }
    overlay = np.zeros_like(rgb)
    heatmap = render_heatmap(
        analysis["probability_heatmap"], (0.0, 1.0),
    )
    pdf = build_pdf(
        result, rgb, overlay, heatmap, tmp_path / "ml-report.pdf",
        render_multiclass(analysis["ml_prediction"].class_map),
        render_legend(), render_heatmap_legend((0, 1)),
    )
    assert pdf.startswith(b"%PDF-")


def test_metrics_ignore_unlabeled_pixels() -> None:
    truth = np.array([[0, 1, 2, 3, 255]], dtype=np.uint8)
    prediction = np.array([[0, 1, 0, 3, 3]], dtype=np.uint8)
    result = segmentation_metrics(truth, prediction)
    assert result["confusion_matrix"][2][0] == 1
    assert result["true_vegetation_coverage_pct"] == 75
    assert result["coverage_error_pp"] == 25
    with pytest.raises(ValueError, match="shapes"):
        segmentation_metrics(truth, prediction[:, :3])
    with pytest.raises(ValueError, match="invalid class"):
        segmentation_metrics(np.array([[4]], dtype=np.uint8), np.array([[0]], dtype=np.uint8))


def test_prediction_dimensions_probabilities_and_model_persistence(tmp_path) -> None:
    colors = np.array([
        [100, 100, 100], [20, 180, 20], [180, 160, 30], [40, 100, 20],
    ], dtype=np.uint8).reshape(1, 4, 3)
    samples = extract_feature_tile(colors).reshape(4, len(FEATURE_NAMES))
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    model = RandomForestClassifier(n_estimators=4, random_state=3).fit(
        np.tile(samples, (2, 1)), labels,
    )
    artifact = tmp_path / "model.joblib"
    save_artifact(model, artifact, {"model_version": "test-only-fixture"})
    loaded = joblib.load(artifact)
    assert isinstance(loaded, RandomForestClassifier)
    with pytest.raises(ValueError, match="not passed"):
        load_accepted_artifact(artifact)
    rgb = np.zeros((11, 13, 3), dtype=np.uint8)
    prediction = predict_rgb(rgb, loaded, MLConfig(tile_rows=4), "test-only-fixture")
    assert prediction.class_map.shape == (11, 13)
    assert prediction.vegetation_mask.shape == (11, 13)
    assert prediction.class_probabilities.shape == (11, 13, 4)
    assert np.allclose(prediction.class_probabilities.sum(axis=2), 1.0)
    assert prediction.method == "vegetation_classifier_ml_rgb"


def test_unaccepted_or_policy_weak_artifact_is_rejected(tmp_path) -> None:
    model = RandomForestClassifier(n_estimators=2, random_state=4).fit(
        np.array([[0], [1], [2], [3]]), np.array([0, 1, 2, 3]),
    )
    artifact = tmp_path / "model.joblib"
    save_artifact(model, artifact, {})
    with pytest.raises(ValueError, match="not passed"):
        load_accepted_artifact(artifact)
    save_artifact(model, artifact, {
        "accepted": True,
        "acceptance": {
            "accepted": True,
            "minimum_mean_iou": 0.79,
            "maximum_coverage_error_pp": 5,
            "maximum_scene_iou_regression_pp": 0.05,
        },
        "test_metrics": {},
    })
    with pytest.raises(ValueError, match="weaker"):
        load_accepted_artifact(artifact)


def test_heatmap_preserves_shape_and_handles_nan_infinity() -> None:
    values = np.array([[np.nan, -np.inf, 0.5], [np.inf, 0.0, 1.0]], dtype=np.float32)
    image = render_heatmap(values, (0.0, 1.0))
    assert image.shape == (2, 3, 3)
    assert image.dtype == np.uint8
    assert render_heatmap_legend((0, 1)).ndim == 3
    assert render_multiclass(np.array([[0, 1], [2, 3]])).shape == (2, 2, 3)
