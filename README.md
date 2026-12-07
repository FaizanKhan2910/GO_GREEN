# Prisehat Green Space Intelligence (`Prisehat Pulse`)

An end-to-end, scientifically transparent Vegetation Intelligence and Green Space Analysis Platform for RGB photographs and 4-band multispectral GeoTIFFs.

- **RGB imagery:** Hybrid SLIC superpixel + multi-index (`ExG`, `ExGR`, `GLI`, `VARI`, `CIVE`, `NGRDI`) + CIE `LAB`/`HSV` + texture-aware segmentation with distance-transform watershed canopy/patch region separation and opt-in cached supervised Random Forest classification. RGB outputs are explicitly labeled as **proxies/estimates**, never true NDVI.
- **Multispectral GeoTIFFs:** True Red/NIR `NDVI = (NIR - Red) / (NIR + Red)` with projected area (`m²`) when CRS is projected.
- **Interactive 10-Section Dashboard (`/`):** Zoom/pan/comparison-slider visual segmentation explorer for 10+ generated layers, coverage/density/health/structure/environmental sections, grounded insights, expandable metric formulas, GPS/Mumbai ward tagging, saved analysis history, and PDF/CSV/JSON/PNG exports.

---

## Quick Start

### Option A: Run locally with `.venv`
```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
cp .env.example .env
# Edit API_KEYS in .env (or keep change-me for local testing)
set -a && source .env && set +a && .venv/bin/uvicorn prisehat_green.api.main:app --reload
```

Open **http://localhost:8000/** for the interactive dashboard.

### Option B: Run with Docker Compose
```bash
cp .env.example .env
docker compose up --build
```
See [DOCKER_SETUP.md](DOCKER_SETUP.md) for healthchecks, volumes, `docker compose down`, and `docker compose logs -f`.

---

## Generated Visualizations (per analysis)

Every analysis saves and serves downloadable, authenticated artifacts under `/api/v1/analyses/{id}/`:
1. `original.jpg` — EXIF-stripped original (or normalized multispectral preview)
2. `mask.png` — Binary vegetation mask
3. `segmentation.png` / `multiclass.png` + `legend.png` — 4-class semantic map (Non-vegetation, Healthy/Dense, Moderate/Sparse, Dry/Stressed)
4. `instances.png` — Uniquely colored watershed-separated canopy/patch regions with IDs
5. `overlay.png` — Transparent vegetation overlay with contours
6. `contours.png` — Outer vegetation, dry-vegetation, and region-split boundaries
7. `density.png` — Local fractional canopy density map
8. `confidence.png` + `confidence-legend.png` — Per-pixel segmentation confidence heatmap
9. `non_vegetation.png` + `non-vegetation-legend.png` — Heuristic urban/environmental non-vegetation map
10. `comparison.png` — Side-by-side Original vs Analyzed composite
11. `heatmap.png` + `heatmap-legend.png` — Spectral index / ML probability heatmap
12. `report.pdf`, `export.csv`, `export.json` — Exportable reports

---

## Verification, Testing & Evaluation

```bash
# Run unit, ML, API, DB, and frontend tests with coverage
.venv/bin/pytest --cov=src --cov-fail-under=85
.venv/bin/ruff check src tests scripts
.venv/bin/mypy src

# Generate synthetic smoke dataset and run evaluation harness
.venv/bin/python scripts/make_sample_dataset.py
.venv/bin/python scripts/evaluate.py \
  --images data/sample_dataset/images \
  --annotations data/sample_dataset/masks \
  --output accuracy.csv
```

### Real-World Accuracy Status
Real Mumbai field accuracy is **not yet measured (unvalidated)**. Synthetic sample scenes under `data/sample_dataset/` verify pipeline integrity only. Before claiming field accuracy, evaluate on >= 100 hand-annotated real photographs spanning high/low/mixed vegetation, urban roads, dry vegetation, green non-vegetation objects (paint/turf/nets), shadows, and low-resolution images.

---

## Engineering Documentation

- [CODEBASE_AUDIT.md](CODEBASE_AUDIT.md) — Complete file-by-file audit and workflow trace
- [BUG_REPORT.md](BUG_REPORT.md) — Verified bugs discovered and resolved
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — Architecture & upgrade blueprint
- [MODEL_DOCUMENTATION.md](MODEL_DOCUMENTATION.md) — Segmentation methodology, metrics, and scientific limitations
- [DOCKER_SETUP.md](DOCKER_SETUP.md) — Container setup, healthchecks, and troubleshooting
- [TEST_REPORT.md](TEST_REPORT.md) — Executed test, E2E, and Docker verification log
- [INTEGRATION.md](INTEGRATION.md) — External API integration examples (`curl`, Python, JS)

## Privacy & Limitations

EXIF metadata is stripped from stored outputs. GPS location is requested only on explicit user action and used only for report tagging; Mumbai ward lookup uses bundled `/web/assets/wards.geojson` with no external geocoding service. Original images are retained for 30 days by default and purged via `make purge` or the Docker `purge` service. Segmented region counts represent visual vegetation patches/canopy clusters, not biological plant counts.
