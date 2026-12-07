from pathlib import Path

import numpy as np

from prisehat_green.report.pdf import build_pdf


def test_pdf_build(tmp_path: Path) -> None:
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    result = {"analysis_id": "test", "external_ref": "FM-1", "created_at": "2026-12-01T16:00:00+05:30",
              "method": {"sensor_type": "rgb", "index": "ExG+GLI+HSV", "label": "Vegetation Index (RGB proxy)", "is_true_ndvi": False},
              "image": {"original_width": 128, "original_height": 128, "processed_width": 128, "processed_height": 128},
              "location": {"latitude": 19.07, "longitude": 72.87, "ward": "K-East", "source": "caller"},
              "metrics": {"coverage_pct": 23.4, "valid_pixels": 16384, "green_pixels": 3834,
                          "density_pct": {"sparse": 30.0, "moderate": 40.0, "dense": 30.0},
                          "mean_index": 0.2, "p90_index": 0.3},
              "score": {"value": 39, "label": "Moderate"}}
    output = build_pdf(result, rgb, rgb, rgb[:, :, 0].astype(np.float32), tmp_path / "report.pdf")
    assert len(output) > 1000
    assert len(output) < 3_000_000
