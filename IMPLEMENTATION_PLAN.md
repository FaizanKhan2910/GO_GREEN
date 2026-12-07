# Implementation Plan — Prisehat Green Space Intelligence Upgrade

## 1. Architecture Strategy & Model Selection

### Selected Segmentation Architecture: Hybrid Multi-Scale CV + Superpixel + Watershed Instance Pipeline (with Cached Supervised RF Opt-In)
Given the repository's lightweight classical stack (`numpy`, `opencv-python-headless`, `scikit-image`, `scikit-learn`, `rasterio`), CPU/ARM64 target environment, and absence of a labeled deep-learning training corpus:
- **Primary RGB Engine (Always Available, Deterministic, Scientifically Transparent):**
  1. **Preprocessing (`ml/preprocessing/`):** Input validation, EXIF orientation, aspect-preserving resize (`LANCZOS`/`INTER_AREA`), optional conservative gray-world white balance, and shadow/illumination profiling.
  2. **Vegetation & Environmental Indices (`ml/vegetation_indices/`):** Compute `ExG`, `ExGR` (`ExG - ExR`), `GLI`, `VARI`, `CIVE`, `NGRDI`, CIE `LAB` (`L*`, `a*`, `b*`), HSV (`H`, `S`, `V`), and multi-scale local texture (`5x5` & `9x9` luminance/ExG standard deviation + Sobel gradient magnitude).
  3. **Superpixel & Region-Aware Segmentation (`ml/segmentation/`):**
     - Adaptive **SLIC superpixels** (`skimage.segmentation.slic`, resolution-scaled region count) align boundaries with real object edges (trees, shrubs, grass beds, roofs, roads) instead of noisy isolated pixels.
     - Pixel + superpixel evidence fusion separates **genuine vegetation** from **cyan/blue-green paint, flat artificial surfaces, bare soil, asphalt/buildings, water, and deep shadows**.
     - **Low-texture synthetic green detection:** Large uniform green regions with near-zero local micro-texture reduce pixel confidence and emit a structured warning (`LOW_TEXTURE_GREEN_DETECTED`), avoiding overconfident claims on painted walls or artificial turf while preserving flat-color unit-test contracts.
  4. **Multiclass Semantic & Non-Vegetation Classification (`ml/classification/`):**
     - **Vegetation semantic classes:** `Non-vegetation`, `Dense/Healthy Vegetation`, `Moderate/Sparse Vegetation`, `Dry/Stressed Vegetation`.
     - **Non-vegetation land-cover estimates (RGB heuristic, marked as estimates):** `Built-up / Pavement`, `Bare Soil`, `Water`, `Deep Shadow`, `Other Non-Vegetation`.
  5. **Instance / Region Separation (`ml/postprocessing/` & `ml/spatial_analysis/`):**
     - Distance-transform + peak-local-maxima **watershed segmentation** on smoothed canopy core masks separates adjacent/overlapping vegetation patches/canopies into uniquely labeled instances (`1..N`), keeping resolution-appropriate granularity (`canopy_regions` vs `leaf_clusters`) and explicitly stating that instances are visual patches, not biological plant counts.
- **Supervised ML Opt-In Upgrade (`ml/models/random_forest.py`, `ml/inference.py`):**
  - Thread-safe LRU/mtime-cached model loader so weights are never reloaded per request.
  - Single-pass `predict_proba()` inference (eliminating duplicate `predict()` tree traversal).
  - Seamless integration with the new `ml/` subpackage structure (`ml/models/`, `ml/preprocessing/`, `ml/segmentation/`, `ml/classification/`, `ml/vegetation_indices/`, `ml/density_analysis/`, `ml/health_analysis/`, `ml/spatial_analysis/`, `ml/postprocessing/`, `ml/visualization/`, `ml/evaluation/`, `ml/inference.py`) while preserving all existing public imports (`prisehat_green.ml.*` and `prisehat_green.core.*`) so existing callers and tests never break.

---

## 2. Work Breakdown

### Phase 1: Modular `ml/` Pipeline & Scientific Metrics Engine
1. Refactor/expand `src/prisehat_green/ml/` into the requested subpackages while keeping backward-compatible re-exports for existing module paths (`ml/config.py`, `ml/dataset.py`, `ml/feature_extractor.py`, `ml/metrics.py`, `ml/postprocessing.py`, `ml/predict.py`, `ml/preprocessing.py`, `ml/train.py`, `ml/evaluate.py`, `ml/validation.py`).
2. Implement **10 mandatory visual artifacts** in `ml/visualization/` & `core/render.py`:
   - `original.jpg`
   - `mask.png` (binary vegetation mask)
   - `segmentation.png` / `multiclass.png` (colored semantic map + `legend.png`)
   - `instances.png` (colored unique instance IDs + region ID labels)
   - `overlay.png` (transparent vegetation overlay)
   - `contours.png` (crisp boundary/contour visualization)
   - `density.png` (local fractional vegetation density map)
   - `confidence.png` (per-pixel confidence heatmap + `confidence-legend.png`)
   - `non_vegetation.png` (non-vegetation land-cover map + `non-vegetation-legend.png`)
   - `comparison.png` (labeled side-by-side Original vs Analyzed view)
   - `heatmap.png` + `heatmap-legend.png` (index/probability heatmap)
3. Implement full **Scientific Metrics Engine** (`coverage`, `density`, `health`, `structure`, `environmental`, `metric_catalog` with formula, methodology, unit, denominator, confidence/validation status, limitations) and rule-grounded **AI Insights Generator** computed strictly from real output values.
4. Fix `analyse_multispectral` double-read and 16-bit preview normalization bug.

### Phase 2: Backend API, SQLite Database & Export Endpoints
1. Add SQLite persistence (`src/prisehat_green/storage/database.py`) with versioned migrations (`schema_migrations`), `analyses` table (indexed `idempotency_key`, metadata, timing, model info, summary JSON), and `sites` + `site_analyses` relational tables. Keep file blobs on `Storage` (`LocalStorage`/`S3Storage`), never large image arrays in SQLite.
2. Add atomic idempotency lookup/insert, structured centralized logging & error classification, fix `create_site` zero-division and sensor-group `analysis_ids` filtering, and fix `RequestValidationError` error code mapping.
3. Expose `GET /api/v1/analyses` (list recent analyses), `GET /api/v1/analyses/{id}/export.csv`, `GET /api/v1/analyses/{id}/export.json`, and all new visualization filenames in `GET /api/v1/analyses/{id}/{filename}`, while maintaining 100% backward compatibility with existing response fields.
4. Upgrade `report/pdf.py` to include the new visualizations, structural/health/environmental summaries, and explicit scientific limitations.

### Phase 3: Comprehensive 10-Section Interactive Dashboard (`web/`)
1. Redesign `index.html`, `style.css`, and `app.js` (keeping existing location utilities `location-utils.js` + `wards.geojson` wired in!) into a responsive, dark-teal analytical platform with all 10 sections:
   1. Analysis Overview (dimensions, timestamp, model/version, sensor type, status, score, processing time)
   2. Visual Segmentation Explorer (interactive tabs for Original, Vegetation Mask, Semantic Segmentation, Instance Map, Density Map, Confidence Map, Non-Vegetation Map, Contours, Overlay, Side-by-Side; zoom, pan, comparison slider, overlay opacity slider, layer legend, per-region inspection, download active visualization)
   3. Vegetation Coverage Analysis (coverage %, non-coverage %, ratio, spatial chart)
   4. Vegetation Density Analysis (sparse/moderate/dense bars + chart + denominator explanation)
   5. Vegetation Health Analysis (greenness/chlorophyll proxy, dry/yellowing/stress indicators, RGB limitations banner)
   6. Vegetation Structure Analysis (instances/patches, min/avg/max region size, canopy distribution, fragmentation, connectivity, edge density)
   7. Environmental Analysis (soil, water, built-up, roads/pavement, shadows, unavailable markers)
   8. AI-Generated Insights (data-driven findings, concerns, spatial observations, limitations, next steps)
   9. Detailed Metric Explorer (expandable cards with definition, value, formula, inputs, interpretation, confidence, limitations)
   10. Exportable Reports (PDF, CSV, JSON, PNG visualization downloads) + recent analysis history loader.
2. Ensure all protected images/files fetch via `X-API-Key` -> Blob URLs, with clean loading skeletons, error states, and zero fabricated/hardcoded metrics.

### Phase 4: Evaluation, Sample Dataset, Docker, Docs & Full Verification
1. Add sample test images/annotations layout (`data/sample_dataset/`) and expand `ml/evaluation/` + `scripts/evaluate.py` with IoU, mIoU, Dice, precision, recall, F1, pixel accuracy, confusion matrix, and scene-category test protocol.
2. Audit/verify `Dockerfile` & `docker-compose.yml` (persistent SQLite + storage volumes, healthchecks, `.env.example`), write `MODEL_DOCUMENTATION.md`, `DOCKER_SETUP.md`, `TEST_REPORT.md`, and update `README.md`.
3. Write comprehensive unit, ML, API, DB, mathematical-invariant, and frontend tests; run `pytest`, `ruff`, `mypy`, Node tests, end-to-end upload verification, and Docker build/startup checks (or report disk constraints if Docker cannot export on this host).
