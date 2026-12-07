"""Comprehensive tests for hybrid segmentation, scientific metrics, SQLite DB, exports, and dashboard."""

import json
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.transform import from_origin
from sklearn.ensemble import RandomForestClassifier

from prisehat_green.api.main import app
from prisehat_green.core.pipeline import analyse_multispectral, analyse_rgb
from prisehat_green.ml.evaluation import evaluate_binary_segmentation, evaluate_multiclass_with_dice
from prisehat_green.ml.feature_extractor import FEATURE_NAMES, extract_feature_tile
from prisehat_green.ml.models.random_forest import (
    clear_model_cache,
    load_accepted_artifact,
    save_artifact,
)
from prisehat_green.storage.database import AnalysisDatabase
from prisehat_green.storage.local import LocalStorage


def _make_multi_canopy_png() -> bytes:
    rng = np.random.default_rng(7)
    arr = np.full((256, 256, 3), (138, 136, 134), dtype=np.int16)
    arr += rng.integers(-6, 7, size=(256, 256, 3), dtype=np.int16)
    img = np.clip(arr, 0, 255).astype(np.uint8)
    yy, xx = np.ogrid[:256, :256]
    for cx, cy, rad in ((60, 64, 34), (190, 70, 36), (125, 188, 38)):
        circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2
        patch = np.clip(
            np.full((256, 256, 3), (32, 142, 40), dtype=np.int16)
            + rng.integers(-18, 19, size=(256, 256, 3), dtype=np.int16),
            0, 255,
        ).astype(np.uint8)
        img[circle] = patch[circle]
    # Add cyan painted square that should NOT be classified as vegetation
    img[18:80, 110:150] = (30, 175, 172)
    out = BytesIO()
    Image.fromarray(img, "RGB").save(out, "PNG")
    return out.getvalue()


def test_rgb_intelligence_invariants_and_instances() -> None:
    rgb, result, index, mask = analyse_rgb(_make_multi_canopy_png())
    metrics = result["metrics"]
    artifacts = result["artifacts"]

    assert 0.0 <= metrics["coverage_pct"] <= 100.0
    assert 0.0 <= metrics["non_vegetation_coverage_pct"] <= 100.0
    assert round(metrics["coverage_pct"] + metrics["non_vegetation_coverage_pct"], 1) == 100.0
    assert metrics["green_pixels"] <= metrics["valid_pixels"]
    assert metrics["green_pixels"] + metrics["non_vegetation_pixels"] == metrics["valid_pixels"]

    density = metrics["density_pct"]
    assert round(density["sparse"] + density["moderate"] + density["dense"], 1) == 100.0

    # Shapes match processed image dimensions
    h, w = rgb.shape[:2]
    assert mask.shape == (h, w)
    assert index.shape == (h, w)
    assert artifacts.class_map.shape == (h, w)
    assert artifacts.instance_map.shape == (h, w)
    assert artifacts.local_density_map.shape == (h, w)
    assert artifacts.confidence_map.shape == (h, w)
    assert artifacts.non_veg_map.shape == (h, w)

    # 3 distinct canopies separated; cyan paint rejected
    assert result["structure"]["instance_count"] >= 3
    assert result["structure"]["patch_count"] >= 3
    assert not mask[40, 130]  # cyan paint pixel excluded

    # Scientific honesty checks
    assert result["method"]["is_true_ndvi"] is False
    assert result["health"]["is_true_chlorophyll_measurement"] is False
    assert result["health"]["status"] == "estimate"
    assert len(result["metric_catalog"]) >= 6
    assert result["insights"]["summary"]


def test_multispectral_preview_normalization_and_unavailable_env() -> None:
    out = BytesIO()
    profile = {
        "driver": "GTiff", "height": 64, "width": 64, "count": 4,
        "dtype": "uint16", "crs": "EPSG:3857", "transform": from_origin(0, 64, 2, 2),
    }
    red = np.full((64, 64), 1000, dtype=np.uint16)
    nir = np.full((64, 64), 1000, dtype=np.uint16)
    nir[10:50, 10:50] = 6000
    with rasterio.open(out, "w+", **profile) as dst:
        dst.write(np.full((64, 64), 500, dtype=np.uint16), 1)
        dst.write(np.full((64, 64), 1500, dtype=np.uint16), 2)
        dst.write(red, 3)
        dst.write(nir, 4)

    preview, result, _, mask = analyse_multispectral(out.getvalue(), 3, 4)
    assert preview.dtype == np.uint8
    assert preview.shape == (64, 64, 3)
    assert result["method"]["is_true_ndvi"] is True
    assert result["environmental"]["status"] == "unavailable"
    assert result["environmental"]["built_up_pavement_pct"] is None
    assert mask.shape == (64, 64)
    assert 30.0 <= result["metrics"]["coverage_pct"] <= 45.0


def test_model_caching_reuses_loaded_artifact(tmp_path, monkeypatch) -> None:
    import joblib

    clear_model_cache()
    colors = np.array(
        [[100, 100, 100], [20, 180, 20], [180, 160, 30], [40, 100, 20]], dtype=np.uint8
    ).reshape(1, 4, 3)
    samples = extract_feature_tile(colors).reshape(4, len(FEATURE_NAMES))
    model = RandomForestClassifier(n_estimators=2, random_state=1).fit(
        np.tile(samples, (2, 1)), np.array([0, 1, 2, 3, 0, 1, 2, 3]),
    )
    artifact = tmp_path / "cached.joblib"
    save_artifact(model, artifact, {
        "model_version": "cache-test",
        "accepted": True,
        "acceptance": {
            "accepted": True,
            "minimum_mean_iou": 0.80,
            "maximum_coverage_error_pp": 5.0,
            "maximum_scene_iou_regression_pp": 0.05,
        },
        "test_metrics": {
            "mean_iou": 0.90,
            "mean_per_image_coverage_error_pp": 1.0,
            "scene_labels_complete": True,
            "scene_comparison": {"park": {"regression_pp": 0.0}},
        },
    })

    load_calls = 0
    original_load = joblib.load

    def counting_load(path):
        nonlocal load_calls
        load_calls += 1
        return original_load(path)

    monkeypatch.setattr(joblib, "load", counting_load)
    load_accepted_artifact(artifact)
    load_accepted_artifact(artifact)
    assert load_calls == 1
    clear_model_cache()


def test_evaluation_metrics_dice_and_confusion_matrix() -> None:
    truth = np.array([[0, 1, 1], [0, 0, 1]], dtype=np.uint8)
    pred = np.array([[0, 1, 0], [0, 1, 1]], dtype=np.uint8)
    binary = evaluate_binary_segmentation(truth > 0, pred > 0)
    assert binary["confusion_matrix"] == [[2, 1], [1, 2]]
    assert 0.0 <= binary["dice"] <= 1.0
    assert 0.0 <= binary["pixel_accuracy"] <= 1.0

    mc_truth = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    mc_pred = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    mc = evaluate_multiclass_with_dice(mc_truth, mc_pred)
    assert mc["pixel_accuracy"] == 1.0
    assert mc["per_class"]["healthy_vegetation"]["dice"] == 1.0


def test_sqlite_database_migrations_and_relations(tmp_path) -> None:
    db = AnalysisDatabase(tmp_path / "test.db")
    assert db.get_schema_version() == 1
    record = {
        "analysis_id": "a-1",
        "external_ref": "REF-1",
        "created_at": "2026-12-02T12:00:00+05:30",
        "processing_time_ms": 42.5,
        "status": "completed",
        "method": {"sensor_type": "rgb", "label": "RGB", "model_version": "hybrid-cv-2.0", "is_true_ndvi": False},
        "location": {"ward": "K-East", "latitude": 19.07, "longitude": 72.87},
        "metrics": {"coverage_pct": 45.0},
        "score": {"value": 75, "label": "Good"},
        "structure": {"instance_count": 3},
    }
    db.save_analysis(record, "idem-1", "a-1/result.json")
    assert db.get_analysis_by_idempotency("idem-1") == "a-1"
    listed = db.list_analyses(limit=10)
    assert len(listed) == 1 and listed[0]["analysis_id"] == "a-1"

    db.save_site("s-1", "2026-12-02T12:05:00+05:30", {"rgb": {"coverage_pct": 45.0}}, [("a-1", "rgb")])
    site = db.get_site("s-1")
    assert site is not None and site["site_id"] == "s-1"


def test_api_all_visualizations_exports_history_and_mixed_sites(tmp_path, monkeypatch) -> None:
    import os

    os.environ["API_KEYS"] = "test-key"
    monkeypatch.setattr(app.state, "storage", LocalStorage(tmp_path / "storage"))
    client = TestClient(app)

    rgb_resp = client.post(
        "/api/v1/analyses",
        headers={"X-API-Key": "test-key"},
        data={"sensor_type": "rgb", "external_ref": "E2E-RGB"},
        files={"image": ("park.png", _make_multi_canopy_png(), "image/png")},
    )
    assert rgb_resp.status_code == 201, rgb_resp.text
    rgb_data = rgb_resp.json()
    aid = rgb_data["analysis_id"]

    # Every required visualization artifact must be downloadable and non-empty
    for key in (
        "original", "overlay", "mask", "segmentation", "multiclass", "legend",
        "instances", "contours", "density", "confidence", "confidence_legend",
        "non_vegetation", "non_vegetation_legend", "comparison", "heatmap",
        "heatmap_legend", "report", "export_csv", "export_json",
    ):
        resp = client.get(rgb_data["urls"][key], headers={"X-API-Key": "test-key"})
        assert resp.status_code == 200, f"Failed fetching {key}"
        assert len(resp.content) > 50

    # Verify CSV and JSON export content
    csv_resp = client.get(f"/api/v1/analyses/{aid}/export.csv", headers={"X-API-Key": "test-key"})
    assert "vegetation_coverage_pct" in csv_resp.text
    json_resp = client.get(f"/api/v1/analyses/{aid}/export.json", headers={"X-API-Key": "test-key"})
    assert json.loads(json_resp.text)["analysis_id"] == aid

    # Verify history listing endpoint
    list_resp = client.get("/api/v1/analyses", headers={"X-API-Key": "test-key"})
    assert list_resp.status_code == 200
    assert any(item["analysis_id"] == aid for item in list_resp.json()["items"])

    # Create a multispectral analysis and verify site partitioning by sensor_type
    buf = BytesIO()
    profile = {
        "driver": "GTiff", "height": 32, "width": 32, "count": 4,
        "dtype": "uint16", "crs": "EPSG:3857", "transform": from_origin(0, 32, 1, 1),
    }
    with rasterio.open(buf, "w+", **profile) as dst:
        dst.write(np.full((32, 32), 1000, dtype=np.uint16), 1)
        dst.write(np.full((32, 32), 1000, dtype=np.uint16), 2)
        dst.write(np.full((32, 32), 1000, dtype=np.uint16), 3)
        dst.write(np.full((32, 32), 5000, dtype=np.uint16), 4)
    ms_resp = client.post(
        "/api/v1/analyses",
        headers={"X-API-Key": "test-key"},
        data={"sensor_type": "auto", "red_band": "3", "nir_band": "4"},
        files={"image": ("sat.tif", buf.getvalue(), "image/tiff")},
    )
    assert ms_resp.status_code == 201
    ms_id = ms_resp.json()["analysis_id"]

    site_resp = client.post(
        "/api/v1/sites",
        headers={"X-API-Key": "test-key"},
        json={"analysis_ids": [aid, ms_id]},
    )
    assert site_resp.status_code == 201
    agg = site_resp.json()["aggregates"]
    assert agg["rgb"]["analysis_ids"] == [aid]
    assert agg["multispectral"]["analysis_ids"] == [ms_id]


def test_frontend_dashboard_sections_and_js_syntax() -> None:
    html = Path("src/prisehat_green/web/index.html").read_text(encoding="utf-8")
    for section_id in (
        "sec-overview", "sec-explorer", "sec-coverage", "sec-density", "sec-health",
        "sec-structure", "sec-environment", "sec-insights", "sec-metrics", "sec-exports",
    ):
        assert f'id="{section_id}"' in html
    check = subprocess.run(["node", "--check", "src/prisehat_green/web/app.js"], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
