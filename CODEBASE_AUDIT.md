# Codebase Audit — Prisehat Green Space Intelligence (`GO_GREEN`)

## 1. Executive Summary

The repository (`prisehat-green` v1.0.0) implements a FastAPI service, deterministic RGB vegetation-index baseline (`ExG + GLI + HSV`), multispectral GeoTIFF `NDVI` path, optional supervised Random Forest pixel classifier (`ml/`), ReportLab PDF generator (`report/pdf.py`), local/S3 file storage (`storage/`), and a static single-page web UI (`web/`).

All 77 existing unit and API tests pass against synthetic solid-color fixtures, `ruff` and `mypy` pass cleanly, and the backend already produces several visualization PNGs (`overlay.png`, `mask.png`, `heatmap.png`, `heatmap-legend.png`, and `multiclass.png`/`legend.png` when ML is enabled). **However**, the platform currently behaves to end users like a numerical-only analyzer with weak segmentation granularity because:

1. **Frontend ignores generated segmentation images:** `src/prisehat_green/web/app.js` only renders `coverage_pct`, `score`, `density_pct`, and the PDF `Download report` button — it never displays `overlay.png`, `mask.png`, `heatmap.png`, `multiclass.png`, contours, instance maps, or comparison views.
2. **Default RGB path is pixel-level Otsu thresholding, not region/instance segmentation:** `src/prisehat_green/core/segment.py` (`rgb_mask`) uses global Otsu thresholding on `ExG` combined with `GLI > 0` and an HSV gate, followed by morphological open/close and tiny-component removal. It has no superpixel grouping, no texture/anti-false-positive reasoning, no instance/canopy separation, no non-vegetation land-cover breakdown, and no spatial structure metrics.
3. **ML pipeline lacks trained weights and caches nothing:** `config/default.yaml` sets `ml.enabled: false`, no weights or labeled corpus exist in the repo, `load_accepted_artifact()` reloads the joblib file on every request, and `predict_rgb()` runs both `model.predict()` and `model.predict_proba()`.
4. **No relational database persistence:** `src/prisehat_green/api/main.py` scans every directory in `storage/` linearly (`storage_impl.list_ids()`) reading `idempotency.txt` on every upload, with no SQLite/SQL schema, no migrations, and no atomic concurrency protection.
5. **Disconnected modules:** `src/prisehat_green/web/location-utils.js`, `src/prisehat_green/web/assets/wards.geojson`, and `src/prisehat_green/report/assets/logo.png` exist in the repository but are not wired into `index.html`, `app.js`, or `report/pdf.py`.

---

## 2. Folder & Module Inventory

| Area | Files | Role & Status |
|---|---|---|
| Config | `config/default.yaml`, `src/prisehat_green/core/config.py` | YAML configuration (`processing`, `rgb`, `dvi`, `ndvi`, `score`, `report`, `ml`). `dvi` is defined in YAML but unused in code. |
| Core CV | `src/prisehat_green/core/{io,indices,segment,metrics,score,render,validate,pipeline}.py` | Image validation/EXIF, `ExG`/`GLI`/`VARI` & `NDVI`, Otsu+HSV binary mask, coverage/density metrics, overlay/mask/heatmap/multiclass rendering. |
| ML Pipeline | `src/prisehat_green/ml/{config,dataset,preprocessing,feature_extractor,metrics,postprocessing,predict,train,evaluate,validation}.py`, `ml/models/random_forest.py` | Modular RF training/evaluation/inference pipeline with 17 pixel+5x5-texture features, tiled inference, and held-out acceptance gates. Not active by default. |
| API | `src/prisehat_green/api/{main,auth,errors,schemas}.py` | FastAPI app with `/health`, `/version`, `POST/GET /api/v1/analyses`, `GET /api/v1/analyses/{id}/{filename}`, `POST/GET /api/v1/sites`, `/web/config.js`, `/`. |
| Storage | `src/prisehat_green/storage/{base,local,s3}.py` | Abstract `Storage` with `LocalStorage` and `S3Storage` backends. No database layer. |
| Report | `src/prisehat_green/report/pdf.py`, `report/assets/logo.png` | 2-page ReportLab PDF report. `logo.png` is unused. |
| Frontend | `src/prisehat_green/web/{index.html,app.js,style.css,location-utils.js}`, `assets/wards.geojson` | Static HTML/CSS/JS UI. Only shows upload card, score, coverage, density bars, and PDF download; `location-utils.js` & `wards.geojson` are unused. |
| Scripts | `scripts/{make_fixtures.py,evaluate.py,purge.py,demo.sh,smoke.sh}` | Synthetic fixture generator, binary annotation CSV evaluator, 30-day retention purge, smoke & demo scripts. |
| Containers | `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Multi-container `service` + `purge` Compose setup; recently updated to fix ARM64 `rasterio` compilation and shared image tagging. |
| Tests | `tests/api/test_api.py`, `tests/unit/*.py`, `tests/frontend/location.test.js` | 77 pytest tests (88% coverage) + Node test for `location-utils.js`. |

---

## 3. End-to-End Workflow Trace

1. **Upload (`web/app.js` -> `POST /api/v1/analyses`):**
   - `app.js` validates file size (`<= 25 MB`) and extension/MIME. If `apiBase` is set in `/web/config.js`, posts `FormData` with `X-API-Key` header; if `apiBase` is empty, runs `analyseDemo()` in browser `<canvas>` (no server persistence or visuals).
2. **Input Validation & Format Detection (`api/main.py`, `core/io.py`):**
   - Reads up to `max_upload_mb + 1`, checks empty/size, calls `detect_format()`, checks `rasterio.MemoryFile` band count `>= 4` for multispectral auto-detection.
   - Validates coordinates, `location_accuracy_m`, `location_source`, and `notes`.
3. **Idempotency Check (`api/main.py`):**
   - Computes SHA-256 of upload + parameters, then iterates over **all** IDs in `storage_impl.list_ids()` reading `idempotency.txt`.
4. **Processing (`core/pipeline.py`):**
   - **RGB:** `load_rgb()` -> `rgb_indices()` (`ExG`, `GLI`, `VARI`) -> `rgb_mask()` (Otsu on `ExG` + `GLI > 0` + HSV hue/sat/val + morph open/close + connected component filter) -> `rgb_density()` -> `calculate_metrics()` -> `score_coverage()`. If `ml.enabled` is true, attempts `predict_with_artifact()` and falls back with `ML_MODEL_FALLBACK`.
   - **Multispectral:** Reads Red & NIR bands via `rasterio`, scales reflectance, computes true `ndvi()`, applies `ndvi >= threshold`, removes small components, computes `ndvi_density()` and projected area `m^2`.
5. **Rendering & Storage (`core/render.py`, `report/pdf.py`, `api/main.py`):**
   - Saves `original.jpg`, `overlay.png`, `mask.png`, `heatmap.png`, `heatmap-legend.png`, `result.json`, `idempotency.txt`, `report.pdf` (plus `multiclass.png`, `legend.png` for ML).
   - No database record is created.
6. **Frontend Visualization (`web/app.js`):**
   - `renderApiResult(payload)` **only** reads `payload.metrics.coverage_pct`, `payload.score`, `payload.metrics.density_pct`, and `payload.urls.report`. All visualization image URLs returned by the backend are discarded.

---

## 4. Model & Segmentation Assessment

- **Current active method (`rgb`):** Rule-based global thresholding (`ExG + GLI + HSV`) with morphological smoothing. It is **not** semantic segmentation (beyond binary mask), **not** instance segmentation, and **not** object detection.
- **Current `ml/` module:** Pixel-wise Random Forest classifier with 17 local features (color, indices, HSV, LAB, 5x5 local std). Capable of 4-class semantic segmentation (`non_vegetation`, `healthy_vegetation`, `sparse_vegetation`, `dry_vegetation`), **but** unactivated (`ml.enabled: false`), lacks trained weights, does not perform instance separation, and does not produce environmental non-vegetation subclasses.
- **Granularity limitation:** For street-level, aerial, and satellite imagery, individual biological leaves cannot be reliably separated unless macro/close-up resolution supports it. The upgraded system must use **resolution-aware hybrid segmentation** (SLIC superpixel region refinement + multi-index spectral/color-space/texture evidence + watershed/connected-component canopy/patch instance separation) and explicitly report granularity as canopy/vegetation patches rather than claiming biological plant/leaf counts.
