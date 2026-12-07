# Bug Report — Prisehat Green Space Intelligence

Each issue below was verified directly in the codebase during the audit.

---

## BUG-01 (Critical): Frontend never displays segmentation visualizations
- **Location:** `src/prisehat_green/web/index.html`, `src/prisehat_green/web/app.js` (`renderApiResult`, lines 299–319)
- **Root Cause:** Backend returns `urls.overlay`, `urls.mask`, `urls.heatmap`, `urls.heatmap_legend` (and `urls.multiclass`, `urls.legend` for ML), but `app.js` never fetches or renders any image outputs. Furthermore, `/api/v1/analyses/{id}/{filename}` requires `X-API-Key`, so plain `<img src>` cannot load protected images without authenticated `fetch()` -> Blob URLs.
- **Impact:** Users only see numerical percentages and cannot visually inspect segmented regions, overlays, heatmaps, or false positives.

## BUG-02 (High): Default RGB segmentation relies solely on global Otsu + HSV pixel threshold
- **Location:** `src/prisehat_green/core/segment.py` (`rgb_mask`, lines 8–30)
- **Root Cause:** Pure per-pixel thresholding has no spatial/superpixel coherence, no texture check for flat green artificial surfaces (painted walls, tarpaulins, turf), no shadow vs dark-foliage separation, no multiclass semantic segmentation (`healthy`, `moderate/sparse`, `dry/stressed`, non-vegetation land-cover), and no instance/region segmentation.
- **Impact:** Green painted/artificial surfaces or lighting artifacts are misclassified without confidence reduction; individual vegetation canopies/patches are merged into an undifferentiated binary mask.

## BUG-03 (High): No database persistence, migrations, or atomic concurrency handling
- **Location:** `src/prisehat_green/api/main.py` (lines 160–165, 240–250)
- **Root Cause:** Metadata is stored only in `storage/<id>/result.json`. Idempotency scans every folder in `storage/` sequentially (`for existing_id in storage_impl.list_ids()`), creating an $O(N)$ bottleneck and a race condition where concurrent identical requests overwrite/duplicate analyses.
- **Impact:** Slow uploads as storage grows, no indexed query/history API, no relational site-to-analysis integrity, and duplicate records under concurrent load.

## BUG-04 (Medium): `analyse_multispectral` double-reads bands and corrupts GeoTIFF preview images
- **Location:** `src/prisehat_green/core/pipeline.py` (lines 107–118, 144–146)
- **Root Cause:**
  1. `src.read(red_band)` and `src.read(nir_band)` are called twice (once cast to float32, then immediately overwritten by raw read).
  2. `preview = src.read(1)` followed by `.astype(np.uint8)` overflows/wraps modulo 256 for `uint16` / `float32` satellite GeoTIFFs (e.g., 0–10000 reflectance) instead of percentile/contrast scaling, and ignores RGB bands when `src.count >= 3`.
- **Impact:** Visual outputs (`original.jpg`, `overlay.png`) for 16-bit/float multispectral GeoTIFFs render garbled/wrapped pixels.

## BUG-05 (Medium): `create_site` crashes on zero valid pixels and misattributes `analysis_ids`
- **Location:** `src/prisehat_green/api/main.py` (`create_site`, lines 295–298)
- **Root Cause:**
  1. Dividing by `total_valid` without guarding `total_valid == 0` causes `ZeroDivisionError` (HTTP 500).
  2. `aggregates[sensor]["analysis_ids"]` sets the entire `payload.analysis_ids` list on each sensor group instead of filtering to only the analyses belonging to that `sensor`.
- **Impact:** Mixed RGB + multispectral site requests return incorrect `analysis_ids` per sensor aggregate.

## BUG-06 (Medium): `request_validation_handler` mislabels all 422 errors as `INVALID_COORDINATES`
- **Location:** `src/prisehat_green/api/main.py` (lines 64–67)
- **Root Cause:** `RequestValidationError` handler hardcodes `"INVALID_COORDINATES"` even when the error is a missing `image` upload field or invalid `SiteRequest` JSON body.
- **Impact:** Misleading API error codes for callers.

## BUG-07 (Medium): ML model reloads from disk on every request and runs double tree traversal
- **Location:** `src/prisehat_green/ml/models/random_forest.py` (`load_accepted_artifact`), `src/prisehat_green/ml/predict.py` (`predict_rgb`, lines 46–48)
- **Root Cause:**
  1. `load_accepted_artifact` calls `joblib.load(path)` on every `analyse_rgb()` call with no cache.
  2. `predict_rgb` calls both `model.predict(flat)` and `model.predict_proba(flat)`, executing tree inference twice per tile.
  3. `core/pipeline.py` line 55 discards ML's semantic classes when computing `metrics["density_pct"]`, overwriting it with `rgb_density(exg, ...)`.
- **Impact:** 2x slower ML inference, unnecessary disk I/O per request, and inconsistent ML density metrics.

## BUG-08 (Medium): Broad/silent exception handling hides errors
- **Location:** `src/prisehat_green/api/main.py` (lines 70–73, 138–139)
- **Root Cause:** `internal_error_handler` returns 500 without logging the exception traceback; GeoTIFF check swallows all exceptions silently without logging.
- **Impact:** Debugging server errors or malformed TIFFs is difficult.

## BUG-09 (Low): Unused frontend location utilities, ward GeoJSON, and PDF logo asset
- **Location:** `src/prisehat_green/web/location-utils.js`, `src/prisehat_green/web/assets/wards.geojson`, `src/prisehat_green/report/assets/logo.png`, `config/default.yaml` (`dvi` section)
- **Root Cause:** Modules/assets exist on disk and are partially documented/tested (`test_frontend_location.py`, `test_wards.py`), but are not imported in `index.html`/`app.js` or `pdf.py`.
- **Impact:** Missing GPS/EXIF/Mumbai-ward tagging in UI and missing visual branding/expanded charts in PDF.
- **Status:** Fixed for `location-utils.js` and `wards.geojson` (now wired into `index.html` and `app.js`).

## BUG-10 (Critical — discovered during test verification): 4-band 16-bit GeoTIFFs rejected by `detect_format`
- **Location:** `src/prisehat_green/core/io.py` (`detect_format`, lines 12–19)
- **Root Cause:** `detect_format()` relied solely on Pillow (`Image.open().verify()`), which raises an exception on 4-band `uint16` / `float32` GeoTIFFs. Existing `tests/api/test_api.py::test_four_band_geotiff` masked this with `assert response.status_code in {201, 400, 500}`.
- **Impact:** Uploading valid multispectral GeoTIFFs to `POST /api/v1/analyses` failed with HTTP 400 `CORRUPT_IMAGE`.
- **Status:** Fixed — `detect_format()` falls back to `rasterio.MemoryFile` when TIFF/BigTIFF magic bytes are present.
