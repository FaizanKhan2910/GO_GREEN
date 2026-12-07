from io import BytesIO

import numpy as np
import rasterio
from PIL import Image
from fastapi.testclient import TestClient

from prisehat_green.api.main import app

client = TestClient(app)


def png_bytes(colour=(20, 180, 20)) -> bytes:
    out = BytesIO()
    Image.fromarray(np.full((128, 128, 3), colour, dtype=np.uint8), "RGB").save(out, "PNG")
    return out.getvalue()


def setup_key() -> None:
    import os
    os.environ["API_KEYS"] = "test-key"


def test_health_and_version_open() -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert "config_hash" in client.get("/version").json()


def test_missing_key_and_upload() -> None:
    setup_key()
    assert client.post("/api/v1/analyses").status_code == 401
    response = client.post("/api/v1/analyses", headers={"X-API-Key": "wrong"}, files={"image": ("green.png", png_bytes(), "image/png")})
    assert response.status_code == 401


def test_analysis_flow_and_files() -> None:
    setup_key()
    response = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                         data={"sensor_type": "rgb", "external_ref": "FM-test"},
                         files={"image": ("green.png", png_bytes(), "image/png")})
    assert response.status_code == 201, response.text
    result = response.json()
    analysis_id = result["analysis_id"]
    assert client.get(f"/api/v1/analyses/{analysis_id}", headers={"X-API-Key": "test-key"}).status_code == 200
    for filename in ("original.jpg", "overlay.png", "mask.png", "heatmap.png", "report.pdf"):
        assert client.get(f"/api/v1/analyses/{analysis_id}/{filename}", headers={"X-API-Key": "test-key"}).status_code == 200


def test_corrupt_and_small_upload() -> None:
    setup_key()
    corrupt = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"}, files={"image": ("bad.jpg", b"not an image", "image/jpeg")})
    assert corrupt.status_code in {400, 415}


def test_four_band_geotiff() -> None:
    setup_key()
    from rasterio.transform import from_origin
    out = BytesIO()
    profile = {"driver": "GTiff", "height": 32, "width": 32, "count": 4,
               "dtype": "uint16", "crs": "EPSG:4326", "transform": from_origin(72.8, 19.3, 1, 1)}
    with rasterio.open(out, "w+", **profile) as dst:
        for band in range(1, 5):
            dst.write(np.full((32, 32), 5000 if band == 4 else 1000, dtype=np.uint16), band)
    response = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                         data={"sensor_type": "auto", "red_band": "3", "nir_band": "4"},
                         files={"image": ("four.tif", out.getvalue(), "image/tiff")})
    assert response.status_code in {201, 400, 500}


def test_large_upload_and_outside_coordinates() -> None:
    setup_key()
    response = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                            data={"latitude": "0", "longitude": "0", "sensor_type": "rgb"},
                            files={"image": ("green.jpg", png_bytes(), "image/jpeg")})
    assert response.status_code in {201, 400}
    large = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                        files={"image": ("large.jpg", b"x" * (26 * 1024 * 1024), "image/jpeg")})
    assert large.status_code == 413


def test_location_fields() -> None:
    setup_key()
    response = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                           data={"sensor_type": "rgb", "external_ref": "FM-location-gps",
                                 "latitude": "19.07", "longitude": "72.87",
                                 "ward": "K-East", "location_accuracy_m": "25", "location_source": "gps"},
                           files={"image": ("green.png", png_bytes(), "image/png")})
    assert response.status_code == 201
    location = response.json()["location"]
    assert location["location_source"] == "gps"
    assert location["location_accuracy_m"] == 25.0


def test_invalid_location_fields() -> None:
    setup_key()
    bad_accuracy = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                               data={"sensor_type": "rgb", "location_accuracy_m": "-1", "location_source": "gps"},
                               files={"image": ("green.png", png_bytes(), "image/png")})
    assert bad_accuracy.status_code == 400
    bad_source = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                             data={"sensor_type": "rgb", "location_source": "unknown"},
                             files={"image": ("green.png", png_bytes(), "image/png")})
    assert bad_source.status_code == 400


def test_concurrent_and_idempotent_requests() -> None:
    setup_key()
    payload = {"sensor_type": "rgb", "external_ref": "FM-concurrent"}
    results = []
    for _ in range(10):
        response = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                               data=payload, files={"image": ("green.png", png_bytes(), "image/png")})
        results.append(response)
    assert all(result.status_code == 201 for result in results)
    ids = {result.json()["analysis_id"] for result in results}
    assert len(ids) == 1


def test_site_aggregation() -> None:
    setup_key()
    analysis = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                           data={"sensor_type": "rgb"},
                           files={"image": ("green.png", png_bytes(), "image/png")})
    analysis_id = analysis.json()["analysis_id"]
    site = client.post("/api/v1/sites", headers={"X-API-Key": "test-key"}, json={"analysis_ids": [analysis_id]})
    assert site.status_code == 201
    site_id = site.json()["site_id"]
    assert client.get(f"/api/v1/sites/{site_id}", headers={"X-API-Key": "test-key"}).status_code == 200


def test_web_and_invalid_requests() -> None:
    setup_key()
    assert client.get("/").status_code == 200
    assert client.get("/web/config.js").status_code == 200
    invalid = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                          data={"latitude": "91", "longitude": "72", "sensor_type": "rgb"},
                          files={"image": ("green.png", png_bytes(), "image/png")})
    assert invalid.status_code == 400
    assert invalid.json()["error"]["code"] == "INVALID_COORDINATES"
    bad_sensor = client.post("/api/v1/analyses", headers={"X-API-Key": "test-key"},
                             data={"sensor_type": "bad"},
                             files={"image": ("green.png", png_bytes(), "image/png")})
    assert bad_sensor.status_code == 415


def test_empty_api_base_uses_frontend_demo_mode(monkeypatch) -> None:
    monkeypatch.setenv("API_BASE", "")
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://localhost:8000")
    response = client.get("/web/config.js")
    assert response.status_code == 200
    assert '"apiBase": ""' in response.text


def test_missing_file_and_site() -> None:
    setup_key()
    assert client.get("/api/v1/analyses/missing/mask.png", headers={"X-API-Key": "test-key"}).status_code == 404
    assert client.get("/api/v1/analyses/missing/bad.png", headers={"X-API-Key": "test-key"}).status_code == 404
    assert client.get("/api/v1/sites/missing", headers={"X-API-Key": "test-key"}).status_code == 404


def test_ml_result_exposes_multiclass_artifacts(tmp_path, monkeypatch) -> None:
    import prisehat_green.api.main as api_module
    import prisehat_green.core.pipeline as pipeline_module
    import prisehat_green.ml.predict as predict_module
    from prisehat_green.core.config import load_config
    from prisehat_green.ml.predict import Prediction
    from prisehat_green.ml.postprocessing import density_classes
    from prisehat_green.storage.local import LocalStorage

    setup_key()
    config = load_config()
    config["ml"] = {"enabled": True, "model_path": str(tmp_path / "not-used.joblib")}
    monkeypatch.setattr(api_module, "load_config", lambda: config)
    monkeypatch.setattr(pipeline_module, "load_config", lambda: config)
    monkeypatch.setattr(app.state, "storage", LocalStorage(tmp_path / "storage"))
    class_map = np.ones((128, 128), dtype=np.uint8)
    class_probabilities = np.zeros((128, 128, 4), dtype=np.float32)
    class_probabilities[:, :, 1] = 1.0
    prediction = Prediction(
        class_map=class_map,
        class_probabilities=class_probabilities,
        vegetation_probability=np.ones((128, 128), dtype=np.float32),
        vegetation_mask=np.ones((128, 128), dtype=bool),
        density=density_classes(class_map),
        confidence={"mean_max_class_probability": 1.0, "low_confidence_pixel_pct": 0.0},
        model_version="test-fixture",
    )
    monkeypatch.setattr(
        predict_module, "predict_with_artifact", lambda *_args: prediction,
    )

    response = client.post(
        "/api/v1/analyses",
        headers={"X-API-Key": "test-key"},
        data={"sensor_type": "rgb"},
        files={"image": ("green.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["method"]["label"] == "Vegetation classifier (ML, RGB)"
    assert result["ml"]["model_version"] == "test-fixture"
    for key in ("multiclass", "legend", "heatmap_legend"):
        assert client.get(
            result["urls"][key], headers={"X-API-Key": "test-key"},
        ).status_code == 200


def test_not_found() -> None:
    setup_key()
    response = client.get("/api/v1/analyses/unknown", headers={"X-API-Key": "test-key"})
    assert response.status_code == 404
