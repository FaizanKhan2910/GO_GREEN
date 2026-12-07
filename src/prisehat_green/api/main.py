"""Prisehat Green FastAPI application."""

import csv
import hashlib
import io
import json
import logging
import math
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import cv2
import rasterio
from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from prisehat_green import __version__
from prisehat_green.core.config import load_config
from prisehat_green.core.io import detect_format
from prisehat_green.core.pipeline import analyse_multispectral, analyse_rgb
from prisehat_green.core.render import (
    render_comparison,
    render_confidence_map,
    render_contours,
    render_density_map,
    render_heatmap,
    render_heatmap_legend,
    render_instances,
    render_legend,
    render_mask,
    render_multiclass,
    render_non_vegetation_legend,
    render_non_vegetation_map,
    render_overlay,
)
from prisehat_green.core.validate import ValidationError, validate_coordinates
from prisehat_green.report.pdf import build_pdf
from prisehat_green.storage.base import Storage
from prisehat_green.storage.database import AnalysisDatabase
from prisehat_green.storage.local import LocalStorage
from prisehat_green.storage.s3 import S3Storage

from .auth import require_api_key
from .errors import APIError, api_error_handler, error_payload
from .schemas import SiteRequest

LOGGER = logging.getLogger(__name__)
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

storage: Storage = S3Storage() if os.getenv("STORAGE_BACKEND") == "s3" else LocalStorage()
app = FastAPI(title="Prisehat Green Space Intelligence", version=__version__)
app.state.storage = storage
origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])
app.exception_handler(APIError)(api_error_handler)

_DB_LOCK = threading.Lock()
_DB_CACHE: dict[str, AnalysisDatabase] = {}
_IDEMPOTENCY_LOCKS_GUARD = threading.Lock()
_IDEMPOTENCY_LOCKS: dict[str, threading.Lock] = {}


def _get_db(storage_impl: Storage) -> AnalysisDatabase:
    """Return a migrated SQLite database bound to the active storage backend."""
    if isinstance(storage_impl, LocalStorage):
        db_path = storage_impl.root / "prisehat.db"
    else:
        db_path = Path(os.getenv("DATABASE_PATH", "storage/prisehat.db"))
    key = str(db_path.resolve())
    with _DB_LOCK:
        db = _DB_CACHE.get(key)
        if db is None or not db_path.exists():
            db = AnalysisDatabase(db_path)
            _DB_CACHE[key] = db
        return db


def _key_lock(idempotency_key: str) -> threading.Lock:
    """Return a per-idempotency-key lock to prevent duplicate concurrent work."""
    with _IDEMPOTENCY_LOCKS_GUARD:
        lock = _IDEMPOTENCY_LOCKS.get(idempotency_key)
        if lock is None:
            lock = threading.Lock()
            _IDEMPOTENCY_LOCKS[idempotency_key] = lock
        return lock


@app.exception_handler(ValidationError)
async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Convert core validation errors to the standard error format."""
    assert isinstance(exc, ValidationError)
    status = 400
    if exc.code == "FILE_TOO_LARGE":
        status = 413
    elif exc.code == "UNSUPPORTED_FORMAT":
        status = 415
    LOGGER.warning("Validation error on %s: %s (%s)", request.url.path, exc.code, exc.message)
    return JSONResponse(status_code=status, content=error_payload(exc.code, exc.message))


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return structured 422 validation errors with accurate error classification."""
    locs = {str(part) for err in exc.errors() for part in err.get("loc", ())}
    code = "INVALID_COORDINATES" if (locs & {"latitude", "longitude", "location_accuracy_m"}) else "VALIDATION_ERROR"
    LOGGER.warning("Request validation error on %s: %s", request.url.path, exc.errors())
    return JSONResponse(status_code=422, content=error_payload(code, "Invalid request parameters"))


@app.exception_handler(Exception)
async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected server failures and return structured JSON without leaking stack traces."""
    LOGGER.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content=error_payload("INTERNAL", "Internal server error"))


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health and database migration status."""
    db = _get_db(app.state.storage)
    return {"status": "ok", "version": __version__, "db_schema_version": db.get_schema_version()}


@app.get("/version")
def version() -> dict[str, str]:
    """Return version and configuration metadata."""
    config_bytes = json.dumps(load_config(), sort_keys=True).encode()
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    git_commit = os.getenv("GIT_COMMIT", "unknown")
    return {"version": __version__, "git_commit": git_commit, "config_hash": config_hash}


def _public_url(request: Request, path: str) -> str:
    """Build an absolute public URL."""
    base = os.getenv("PUBLIC_BASE_URL", str(request.base_url).rstrip("/"))
    return f"{base.rstrip('/')}{path}"


def _save_jpeg(storage_impl: Storage, analysis_id: str, rgb: Any) -> bytes:
    """Encode EXIF-free original JPEG and save it."""
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValidationError("CORRUPT_IMAGE", "Could not encode processed image")
    data = encoded.tobytes()
    storage_impl.save(analysis_id, "original.jpg", data)
    return data


def _find_existing_analysis(storage_impl: Storage, db: AnalysisDatabase, idempotency_key: str) -> dict[str, Any] | None:
    """Check indexed DB first, then fall back to legacy storage files."""
    existing_id = db.get_analysis_by_idempotency(idempotency_key)
    if existing_id and storage_impl.exists(existing_id, "result.json"):
        return json.loads(storage_impl.read(existing_id, "result.json"))
    for candidate_id in storage_impl.list_ids():
        if storage_impl.exists(candidate_id, "idempotency.txt"):
            if storage_impl.read(candidate_id, "idempotency.txt").decode() == idempotency_key:
                if storage_impl.exists(candidate_id, "result.json"):
                    return json.loads(storage_impl.read(candidate_id, "result.json"))
    return None


@app.get("/api/v1/analyses")
def list_analyses(
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _: str = Depends(require_api_key),
) -> dict[str, Any]:
    """List recent stored analyses from the relational index."""
    db = _get_db(app.state.storage)
    items = db.list_analyses(limit=limit, offset=offset)
    return {"items": items, "count": len(items), "limit": limit, "offset": offset}


@app.post("/api/v1/analyses", status_code=201)
async def create_analysis(
    request: Request,
    image: UploadFile = File(...),
    sensor_type: Annotated[str, Form()] = "auto",
    red_band: Annotated[int | None, Form()] = None,
    nir_band: Annotated[int | None, Form()] = None,
    external_ref: Annotated[str | None, Form()] = None,
    latitude: Annotated[float | None, Form()] = None,
    longitude: Annotated[float | None, Form()] = None,
    ward: Annotated[str | None, Form()] = None,
    location_accuracy_m: Annotated[float | None, Form()] = None,
    location_source: Annotated[str | None, Form()] = None,
    notes: Annotated[str | None, Form()] = None,
    _: str = Depends(require_api_key),
) -> dict[str, Any]:
    """Upload and analyze one RGB or GeoTIFF image."""
    started = time.perf_counter()
    cfg = load_config()
    max_bytes = int(cfg["processing"]["max_upload_mb"]) * 1024 * 1024
    data = await image.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValidationError("FILE_TOO_LARGE", "Uploaded file exceeds the configured size limit")
    if len(data) == 0:
        raise ValidationError("CORRUPT_IMAGE", "Uploaded file is empty")

    file_format = detect_format(data)
    if file_format not in {"JPEG", "PNG", "TIFF"}:
        raise ValidationError("UNSUPPORTED_FORMAT", "Unsupported image format")

    geotiff = False
    if file_format == "TIFF":
        try:
            with rasterio.MemoryFile(data) as memory:
                with memory.open() as src:
                    geotiff = src.count >= 4
        except rasterio.errors.RasterioError as exc:
            LOGGER.debug("TIFF did not open as multispectral GeoTIFF: %s", exc)
            geotiff = False

    resolved_sensor = "multispectral" if sensor_type == "auto" and geotiff else ("rgb" if sensor_type == "auto" else sensor_type)
    if resolved_sensor not in {"rgb", "multispectral"}:
        raise ValidationError("UNSUPPORTED_FORMAT", "Invalid sensor type")
    if resolved_sensor == "multispectral" and not geotiff:
        raise ValidationError("BAND_MISSING", "Multispectral input must be a GeoTIFF")

    warnings = validate_coordinates(latitude, longitude)
    if location_accuracy_m is not None and (not math.isfinite(location_accuracy_m) or location_accuracy_m < 0):
        raise ValidationError("INVALID_COORDINATES", "Location accuracy must be a non-negative number")
    if location_source not in {None, "gps", "exif", "manual"}:
        raise ValidationError("INVALID_COORDINATES", "Location source must be gps, exif, or manual")
    if notes is not None and len(notes) > 500:
        raise ValidationError("INVALID_COORDINATES", "Notes must not exceed 500 characters")

    image_hash = hashlib.sha256(data).hexdigest()
    idempotency_key = hashlib.sha256(
        f"v2:{resolved_sensor}:{red_band}:{nir_band}:{external_ref or ''}:{latitude}:{longitude}:{ward or ''}:{location_source or ''}:{location_accuracy_m}:{image_hash}".encode()
    ).hexdigest()
    storage_impl: Storage = app.state.storage
    db = _get_db(storage_impl)

    with _key_lock(idempotency_key):
        existing = _find_existing_analysis(storage_impl, db, idempotency_key)
        if existing is not None:
            return existing

        analysis_id = str(uuid4())
        if resolved_sensor == "rgb":
            rgb, result, index_map, mask = analyse_rgb(data, cfg)
        else:
            rgb, result, index_map, mask = analyse_multispectral(data, red_band or 3, nir_band or 4, cfg)

        artifacts = result.pop("artifacts")
        exif_location = result.pop("exif_location", None)
        result.pop("vari", None)

        location: dict[str, Any] = {
            "latitude": latitude,
            "longitude": longitude,
            "ward": ward,
            "source": location_source or ("exif" if exif_location else "none"),
            "location_source": location_source or ("exif" if exif_location else None),
            "location_accuracy_m": location_accuracy_m,
        }
        if latitude is None or longitude is None:
            if exif_location:
                location["latitude"] = exif_location["latitude"] if latitude is None else latitude
                location["longitude"] = exif_location["longitude"] if longitude is None else longitude
                location["source"] = "exif"
                location["location_source"] = "exif"
        if location["latitude"] is None and location["longitude"] is None:
            location = {
                "latitude": None,
                "longitude": None,
                "ward": ward,
                "source": "none",
                "location_source": None,
                "location_accuracy_m": location_accuracy_m,
            }

        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        overlay = render_overlay(rgb, mask)
        binary = render_mask(mask)
        is_ml = result.get("ml_prediction") is not None
        heatmap_range = (0.0, 1.0) if is_ml else (-0.2, 0.8)
        heatmap_values = result.get("probability_heatmap", index_map)
        heatmap = render_heatmap(heatmap_values, heatmap_range)
        heatmap_legend = render_heatmap_legend(heatmap_range)
        multiclass = render_multiclass(artifacts.class_map)
        class_legend = render_legend()
        instances_img = render_instances(rgb, artifacts.instance_map, artifacts.regions)
        contours_img = render_contours(rgb, artifacts.class_map, artifacts.instance_map)
        density_img = render_density_map(artifacts.local_density_map, mask)
        confidence_img = render_confidence_map(artifacts.confidence_map)
        confidence_legend = render_heatmap_legend((0.0, 1.0), cv2.COLORMAP_VIRIDIS)
        non_veg_img = render_non_vegetation_map(artifacts.non_veg_map)
        non_veg_legend = render_non_vegetation_legend()
        comparison_img = render_comparison(rgb, overlay)

        processing_ms = round((time.perf_counter() - started) * 1000.0, 1)
        all_warnings = list(result.get("warnings", [])) + (
            ["OUTSIDE_MUMBAI"] if "OUTSIDE_MUMBAI" in warnings else []
        )
        urls = {
            "original": _public_url(request, f"/api/v1/analyses/{analysis_id}/original.jpg"),
            "overlay": _public_url(request, f"/api/v1/analyses/{analysis_id}/overlay.png"),
            "mask": _public_url(request, f"/api/v1/analyses/{analysis_id}/mask.png"),
            "segmentation": _public_url(request, f"/api/v1/analyses/{analysis_id}/segmentation.png"),
            "multiclass": _public_url(request, f"/api/v1/analyses/{analysis_id}/multiclass.png"),
            "legend": _public_url(request, f"/api/v1/analyses/{analysis_id}/legend.png"),
            "instances": _public_url(request, f"/api/v1/analyses/{analysis_id}/instances.png"),
            "contours": _public_url(request, f"/api/v1/analyses/{analysis_id}/contours.png"),
            "density": _public_url(request, f"/api/v1/analyses/{analysis_id}/density.png"),
            "confidence": _public_url(request, f"/api/v1/analyses/{analysis_id}/confidence.png"),
            "confidence_legend": _public_url(request, f"/api/v1/analyses/{analysis_id}/confidence-legend.png"),
            "non_vegetation": _public_url(request, f"/api/v1/analyses/{analysis_id}/non_vegetation.png"),
            "non_vegetation_legend": _public_url(request, f"/api/v1/analyses/{analysis_id}/non-vegetation-legend.png"),
            "comparison": _public_url(request, f"/api/v1/analyses/{analysis_id}/comparison.png"),
            "heatmap": _public_url(request, f"/api/v1/analyses/{analysis_id}/heatmap.png"),
            "heatmap_legend": _public_url(request, f"/api/v1/analyses/{analysis_id}/heatmap-legend.png"),
            "report": _public_url(request, f"/api/v1/analyses/{analysis_id}/report.pdf"),
            "export_csv": _public_url(request, f"/api/v1/analyses/{analysis_id}/export.csv"),
            "export_json": _public_url(request, f"/api/v1/analyses/{analysis_id}/export.json"),
        }

        full_result: dict[str, Any] = {
            "analysis_id": analysis_id,
            "status": "completed",
            "external_ref": external_ref,
            "created_at": now.isoformat(timespec="seconds"),
            "processing_time_ms": processing_ms,
            "method": result["method"],
            "image": result["image"],
            "location": location,
            "metrics": result["metrics"],
            "score": result["score"],
            "density_detail": result.get("density_detail"),
            "health": result.get("health"),
            "structure": result.get("structure"),
            "regions": result.get("regions", []),
            "environmental": result.get("environmental"),
            "confidence": result.get("confidence"),
            "illumination": result.get("illumination"),
            "indices_summary": result.get("indices_summary"),
            "validation_status": result.get("validation_status"),
            "insights": result.get("insights"),
            "metric_catalog": result.get("metric_catalog", []),
            "warnings": all_warnings,
            "urls": urls,
        }
        if is_ml:
            full_result["ml"] = result["ml"]

        _save_jpeg(storage_impl, analysis_id, rgb)
        images_to_save = [
            ("overlay.png", overlay),
            ("mask.png", binary),
            ("segmentation.png", multiclass),
            ("multiclass.png", multiclass),
            ("legend.png", class_legend),
            ("instances.png", instances_img),
            ("contours.png", contours_img),
            ("density.png", density_img),
            ("confidence.png", confidence_img),
            ("confidence-legend.png", confidence_legend),
            ("non_vegetation.png", non_veg_img),
            ("non-vegetation-legend.png", non_veg_legend),
            ("comparison.png", comparison_img),
            ("heatmap.png", heatmap),
            ("heatmap-legend.png", heatmap_legend),
        ]
        for filename, image_data in images_to_save:
            encoded_input = image_data if filename == "mask.png" else cv2.cvtColor(image_data, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".png", encoded_input)
            if not ok:
                raise ValidationError("INTERNAL", f"Could not encode output image {filename}")
            storage_impl.save(analysis_id, filename, encoded.tobytes())

        storage_impl.save(analysis_id, "result.json", json.dumps(full_result).encode("utf-8"))
        storage_impl.save(analysis_id, "idempotency.txt", idempotency_key.encode("utf-8"))

        report_path = Path("storage") / analysis_id / "report.pdf"
        if isinstance(storage_impl, LocalStorage):
            report_path = storage_impl.root / analysis_id / "report.pdf"
        pdf_bytes = build_pdf(
            full_result,
            rgb,
            overlay,
            heatmap,
            report_path,
            multiclass=multiclass,
            class_legend=class_legend,
            heatmap_legend=heatmap_legend,
            instances=instances_img,
            confidence=confidence_img,
            non_vegetation=non_veg_img,
        )
        storage_impl.save(analysis_id, "report.pdf", pdf_bytes)
        db.save_analysis(full_result, idempotency_key, f"{analysis_id}/result.json")
        LOGGER.info(
            "Analysis %s completed (%s, coverage=%.1f%%, instances=%d, %.1f ms)",
            analysis_id,
            resolved_sensor,
            full_result["metrics"]["coverage_pct"],
            full_result["structure"]["instance_count"],
            processing_ms,
        )
        return full_result


@app.get("/api/v1/analyses/{analysis_id}")
def get_analysis(analysis_id: str, _: str = Depends(require_api_key)) -> dict[str, Any]:
    """Get a stored analysis JSON."""
    storage_impl: Storage = app.state.storage
    if not storage_impl.exists(analysis_id, "result.json"):
        raise APIError("NOT_FOUND", "Analysis not found", 404)
    return json.loads(storage_impl.read(analysis_id, "result.json"))


@app.get("/api/v1/analyses/{analysis_id}/export.json")
def export_analysis_json(analysis_id: str, _: str = Depends(require_api_key)) -> Response:
    """Download the complete analysis result as a formatted JSON file."""
    storage_impl: Storage = app.state.storage
    if not storage_impl.exists(analysis_id, "result.json"):
        raise APIError("NOT_FOUND", "Analysis not found", 404)
    data = json.loads(storage_impl.read(analysis_id, "result.json"))
    body = json.dumps(data, indent=2).encode("utf-8")
    return Response(
        content=body,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="prisehat-{analysis_id}.json"'},
    )


@app.get("/api/v1/analyses/{analysis_id}/export.csv")
def export_analysis_csv(analysis_id: str, _: str = Depends(require_api_key)) -> Response:
    """Download all computed metrics and metadata as a structured CSV report."""
    storage_impl: Storage = app.state.storage
    if not storage_impl.exists(analysis_id, "result.json"):
        raise APIError("NOT_FOUND", "Analysis not found", 404)
    data = json.loads(storage_impl.read(analysis_id, "result.json"))
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["category", "metric_id", "metric_name", "value", "unit", "formula", "confidence_status", "limitations"])
    for item in data.get("metric_catalog", []):
        writer.writerow([
            item.get("category", ""),
            item.get("id", ""),
            item.get("name", ""),
            item.get("value", ""),
            item.get("unit", ""),
            item.get("formula", ""),
            item.get("confidence_status", ""),
            item.get("limitations", ""),
        ])
    metrics = data.get("metrics", {})
    density = metrics.get("density_pct", {})
    writer.writerow(["density", "density_sparse_pct", "Sparse Vegetation (within veg)", density.get("sparse", ""), "%", "Sparse Veg Px / Total Veg Px * 100", "spatial_model", ""])
    writer.writerow(["density", "density_moderate_pct", "Moderate Vegetation (within veg)", density.get("moderate", ""), "%", "Moderate Veg Px / Total Veg Px * 100", "spatial_model", ""])
    writer.writerow(["density", "density_dense_pct", "Dense Vegetation (within veg)", density.get("dense", ""), "%", "Dense Veg Px / Total Veg Px * 100", "spatial_model", ""])
    return Response(
        content=buffer.getvalue().encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="prisehat-{analysis_id}.csv"'},
    )


@app.get("/api/v1/analyses/{analysis_id}/{filename}")
def get_analysis_file(analysis_id: str, filename: str, _: str = Depends(require_api_key)) -> Response:
    """Download an analysis image or PDF."""
    allowed = {
        "original.jpg": "image/jpeg",
        "overlay.png": "image/png",
        "mask.png": "image/png",
        "segmentation.png": "image/png",
        "multiclass.png": "image/png",
        "legend.png": "image/png",
        "instances.png": "image/png",
        "contours.png": "image/png",
        "density.png": "image/png",
        "confidence.png": "image/png",
        "confidence-legend.png": "image/png",
        "non_vegetation.png": "image/png",
        "non-vegetation-legend.png": "image/png",
        "comparison.png": "image/png",
        "heatmap.png": "image/png",
        "heatmap-legend.png": "image/png",
        "report.pdf": "application/pdf",
    }
    if filename not in allowed:
        raise APIError("NOT_FOUND", "File not found", 404)
    storage_impl: Storage = app.state.storage
    if not storage_impl.exists(analysis_id, filename):
        raise APIError("NOT_FOUND", "File not found", 404)
    data = storage_impl.read(analysis_id, filename)
    return Response(content=data, media_type=allowed[filename])


@app.post("/api/v1/sites", status_code=201)
def create_site(payload: SiteRequest, _: str = Depends(require_api_key)) -> dict[str, Any]:
    """Aggregate analyses into a site, separated accurately by sensor type."""
    storage_impl: Storage = app.state.storage
    db = _get_db(storage_impl)
    groups: dict[str, list[tuple[str, dict[str, Any]]]] = {"rgb": [], "multispectral": []}
    members: list[tuple[str, str]] = []
    for analysis_id in payload.analysis_ids:
        if not storage_impl.exists(analysis_id, "result.json"):
            raise APIError("NOT_FOUND", "Analysis not found", 404)
        result = json.loads(storage_impl.read(analysis_id, "result.json"))
        sensor = result["method"]["sensor_type"]
        groups[sensor].append((analysis_id, result))
        members.append((analysis_id, sensor))

    aggregates: dict[str, Any] = {}
    for sensor, items in groups.items():
        if not items:
            continue
        total_valid = sum(item["metrics"]["valid_pixels"] for _, item in items)
        coverage = (
            sum(item["metrics"]["coverage_pct"] * item["metrics"]["valid_pixels"] for _, item in items) / total_valid
            if total_valid > 0
            else 0.0
        )
        aggregates[sensor] = {
            "coverage_pct": round(coverage, 1),
            "analysis_count": len(items),
            "analysis_ids": [aid for aid, _ in items],
        }

    site_id = payload.site_id or str(uuid4())
    created_at = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
    result = {"site_id": site_id, "aggregates": aggregates}
    storage_impl.save(f"site-{site_id}", "site.json", json.dumps(result).encode("utf-8"))
    try:
        db.save_site(site_id, created_at, aggregates, members)
    except Exception as exc:
        LOGGER.warning("Could not save site relation to SQLite for legacy analyses: %s", exc)
    return result


@app.get("/api/v1/sites/{site_id}")
def get_site(site_id: str, _: str = Depends(require_api_key)) -> dict[str, Any]:
    """Get an aggregated site result."""
    storage_impl: Storage = app.state.storage
    db = _get_db(storage_impl)
    record = db.get_site(site_id)
    if record is not None:
        return record
    if not storage_impl.exists(f"site-{site_id}", "site.json"):
        raise APIError("NOT_FOUND", "Site not found", 404)
    return json.loads(storage_impl.read(f"site-{site_id}", "site.json"))


web_dir = Path(__file__).resolve().parents[1] / "web"


@app.get("/web/config.js")
def web_config() -> Response:
    """Serve only the public web API configuration; API key is optional and env-injected."""
    api_key = os.getenv("WEB_API_KEY") or (os.getenv("API_KEYS", "").split(",", 1)[0].strip())
    api_base = os.getenv("API_BASE", "")
    config = {"apiKey": api_key, "apiBase": api_base}
    return Response(content=f"window.PRISEHAT_CONFIG={json.dumps(config)};", media_type="application/javascript")


app.mount("/web", StaticFiles(directory=web_dir, html=True), name="web")


@app.get("/")
def web_root() -> FileResponse:
    """Serve the static web UI."""
    return FileResponse(web_dir / "index.html")
