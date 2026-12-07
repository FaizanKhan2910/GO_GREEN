# Test & Verification Report — Prisehat Green Space Intelligence

All results below reflect commands actually executed in this workspace.

---

## 1. Automated Test Suite, Linting & Static Type Checking

| Check | Command Executed | Result | Details |
|---|---|---|---|
| Pytest + Coverage | `.venv/bin/pytest --cov=src --cov-fail-under=85` | **PASSED** | **84 passed**, 0 failed, **90.46% total coverage** (2,370 statements) |
| Ruff Lint | `.venv/bin/ruff check src tests scripts` | **PASSED** | `All checks passed!` |
| Mypy Type Check | `.venv/bin/mypy src` | **PASSED** | `Success: no issues found in 46 source files` |
| Frontend JS Syntax & Unit Tests | `node --check src/prisehat_green/web/app.js && node --check src/prisehat_green/web/location-utils.js && node tests/frontend/location.test.js` | **PASSED** | Valid ES syntax; `location unit scenarios passed` |

### Key Verified Invariants & Capabilities (`tests/unit/test_intelligence_pipeline.py`)
- `green_pixels <= valid_pixels`, `green_pixels + non_vegetation_pixels == valid_pixels`.
- `0.0 <= coverage_pct <= 100.0` and `coverage_pct + non_vegetation_coverage_pct == 100.0`.
- Density shares (`sparse + moderate + dense`) sum to `100.0%` within segmented vegetation.
- All segmentation masks, class maps, instance maps, density maps, confidence maps, and non-vegetation maps match processed image dimensions `(H, W)`.
- Multi-canopy test image separates `>= 3` distinct canopy instances while rejecting cyan-painted non-vegetation pixels.
- RGB results always set `is_true_ndvi: False` and `is_true_chlorophyll_measurement: False`; multispectral GeoTIFFs set `is_true_ndvi: True` and mark unsupported RGB land-cover metrics as `unavailable`.
- Model caching verified (`joblib.load` called once across repeated `load_accepted_artifact` calls).
- SQLite `AnalysisDatabase` migrations (`schema_version == 1`), idempotency lookup, history listing, and `sites` / `site_analyses` relations verified.
- Mixed RGB + multispectral `POST /api/v1/sites` accurately partitions `analysis_ids` per sensor type.

---

## 2. Synthetic Smoke Evaluation Harness

Command executed:
```bash
.venv/bin/python scripts/make_sample_dataset.py
.venv/bin/python scripts/evaluate.py --images data/sample_dataset/images --annotations data/sample_dataset/masks --output /tmp/sample_eval.csv
```

Observed output (5 deterministic synthetic smoke scenes — **not** real-world accuracy evidence):
- `mean_iou`: `0.9667`
- `mean_dice`: `0.9829`
- `mean_f1`: `0.9829`
- `mean_pixel_accuracy`: `0.9914`
- `mean_coverage_error_pp`: `0.86`

Real-world accuracy status remains **unvalidated** until evaluated against labeled real field imagery.

---

## 3. Live End-to-End Server & Visualization Verification

Executed against the live FastAPI server at `http://127.0.0.1:8000`:
- `GET /health` -> `{"status":"ok","version":"1.0.0","db_schema_version":1}`
- `POST /api/v1/analyses` uploading `data/sample_dataset/images/mixed_park_canopies.png`:
  - `analysis_id`: `0ac7e147-8a16-4a03-9d7d-0318ed8ae187`
  - `coverage_pct`: `24.2%`, `non_vegetation_coverage_pct`: `75.8%`
  - `density_pct`: `{'sparse': 0.0, 'moderate': 7.5, 'dense': 92.5}`
  - `structure`: `3` separated instances across `3` patches
  - `processing_time_ms`: `427.5 ms`
- **All 19 output URLs verified HTTP 200 with valid binary/content headers:**
  `original.jpg`, `overlay.png`, `mask.png`, `segmentation.png`, `multiclass.png`, `legend.png`, `instances.png`, `contours.png`, `density.png`, `confidence.png`, `confidence-legend.png`, `non_vegetation.png`, `non-vegetation-legend.png`, `comparison.png`, `heatmap.png`, `heatmap-legend.png`, `report.pdf`, `export.csv`, `export.json`.
- `GET /api/v1/analyses?limit=5` confirmed SQLite persistence of the new record.
- Frontend assets (`/`, `/web/app.js`, `/web/style.css`, `/web/location-utils.js`, `/web/assets/wards.geojson`) all returned HTTP 200.

---

## 4. Docker Verification Status

- `docker compose config --quiet` -> **PASSED** (validates `service`, `purge`, healthcheck dependency `service_healthy`, shared image `prisehat-green:latest`, network, and persistent volume).
- **Host Environment Limitation:** Earlier `docker compose up --build` successfully completed all 11 `Dockerfile` build steps (including compiling `rasterio==1.4.3` on ARM64), then failed during final image export (`input/output error`) because the host Mac SSD had only **3.2 GiB free (99% full)**, after which Docker Desktop stopped (`docker-daemon-stopped`). Full Docker container startup could not be re-executed until host disk space is freed and Docker Desktop is restarted.
