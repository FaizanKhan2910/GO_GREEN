# Model & Segmentation Documentation — Prisehat Green Space Intelligence

## 1. Architecture Selection Rationale

After auditing the codebase, hardware constraints (CPU / ARM64), lightweight Python dependencies (`numpy`, `opencv-python-headless`, `scikit-image`, `scikit-learn`, `rasterio`), and the absence of a large labeled deep-learning corpus, we selected a **two-tier deterministic + opt-in supervised segmentation architecture** rather than shipping unvalidated deep-learning weights (DeepLabV3+, SegFormer, Mask R-CNN, YOLO-Seg, U-Net):

| Path | Active by Default | Input Type | Methodology | Validation Status |
|---|---|---|---|---|
| **Hybrid CV + Superpixel + Watershed (`hybrid-cv-2.0`)** | Yes | RGB (JPG/PNG/RGB TIFF) | Multi-index (`ExG`, `ExGR`, `GLI`, `VARI`, `CIVE`, `NGRDI`) + CIE `LAB` & `HSV` gates + adaptive SLIC superpixel boundary alignment + texture variance check + Euclidean distance-transform watershed instance separation | **Unvalidated on real field ground truth** (smoke-verified on synthetic scenes only) |
| **Multispectral True NDVI (`ndvi-spatial-2.0`)** | Yes (auto-detected on 4+ band GeoTIFF) | 4-band GeoTIFF (Red + NIR) | True `(NIR - Red) / (NIR + Red)` reflectance ratio + connected component filtering + spatial density & watershed structure analysis | Physics-based spectral ratio (`is_true_ndvi: true`) |
| **Supervised Random Forest (`vegetation_classifier_ml_rgb`)** | Opt-in (`ml.enabled: true` + accepted artifact) | RGB | 17-feature tiled Random Forest (`ml/feature_extractor.py`), mtime-cached in memory (`ml/models/random_forest.py`), single-pass `predict_proba` inference | Requires held-out `mean_iou >= 0.80`, `coverage_error <= 5 pp`, and no scene regression `> 5 pp` |

---

## 2. Modular Pipeline Layout (`src/prisehat_green/ml/`)

- `ml/preprocessing/`: EXIF-safe image loading, finite/range validation, aspect-preserving resize, gray-world white balance, illumination/shadow profiling.
- `ml/vegetation_indices/`: `ExG`, `ExR`, `ExGR`, `GLI`, `VARI`, `CIVE`, `NGRDI`, HSV, CIE `LAB`, 5x5 local luminance/ExG standard deviation, Sobel gradient magnitude.
- `ml/segmentation/`: Resolution-adaptive SLIC superpixel fusion (`segment_vegetation_hybrid`), cyan/blue-green paint rejection, textured dry/senescent foliage separation, low-texture synthetic green risk detection, and continuous per-pixel confidence map `[0.05, 0.99]`.
- `ml/classification/`: Heuristic RGB non-vegetation surface breakdown (`built_up_pavement`, `bare_soil`, `water`, `deep_shadow`, `other_non_vegetation`) with explicit `unavailable` marking for multispectral NIR+Red GeoTIFFs.
- `ml/density_analysis/`: Sliding-window local fractional canopy cover combined with semantic/spectral vigor, producing Sparse/Moderate/Dense shares with consistent denominators summing to 100.0% within vegetation and explicit shares of valid pixels.
- `ml/health_analysis/`:
  - RGB: Visual greenness/chlorophyll proxy (`ExGR` + `VARI`), yellowing/stress share, dry/senescent share, LAB color variance — **explicitly labeled as estimates (`is_true_chlorophyll_measurement: false`)**.
  - Multispectral: True NDVI mean, P90 NDVI, and vigor bands (`>= 0.60`, `0.35–0.60`, `< 0.35`).
- `ml/spatial_analysis/`: Euclidean distance transform + `peak_local_max` + watershed region partitioning (`instance_map`), patch connectivity, fragmentation index `1 - (largest_patch / total_veg)`, edge density, quadrant distribution, and top-20 inspectable region bounding boxes.
- `ml/postprocessing/`: Morphological cleanup, small-component filtering, contour extraction.
- `ml/visualization/`: Renders all 10+ downloadable maps and legends (`overlay`, `mask`, `segmentation`/`multiclass`, `instances`, `contours`, `density`, `confidence`, `non_vegetation`, `comparison`, `heatmap`).
- `ml/evaluation/`: IoU, Mean IoU, Dice, Precision, Recall, F1, Pixel Accuracy, Coverage Error, and Confusion Matrix.
- `ml/inference.py`: Unified orchestrator + grounded `generate_ai_insights()` + expandable `build_metric_catalog()`.

---

## 3. Scientific Guardrails & Limitations

1. **No Fake NDVI:** RGB outputs always set `is_true_ndvi: false` and never call `ExG`/`VARI` true NDVI.
2. **Granularity Honesty:** Segmented regions are labeled `canopy_and_patch_regions` or `vegetation_patches` and represent visually separable canopy clusters — **not** verified biological plant or individual leaf counts.
3. **False-Positive Awareness:** Cyan/blue-green painted surfaces are filtered via chromatic + LAB `a*` gates; large flat low-texture green surfaces reduce per-pixel confidence and trigger `LOW_TEXTURE_GREEN_DETECTED` in mixed scenes.
4. **Real-World Accuracy Status:** Real Mumbai field accuracy is **unvalidated**. Collect >= 100 hand-annotated field images covering high/low/mixed vegetation, urban roads, dry foliage, green non-vegetation objects, shadows, and low-resolution scenes, then run `scripts/evaluate.py` or `python -m prisehat_green.ml.train`.
