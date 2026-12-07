"""Image loading and EXIF handling."""

from io import BytesIO
from typing import Any

import numpy as np
from PIL import ExifTags, Image, ImageOps

from .validate import ValidationError


def detect_format(data: bytes) -> str:
    """Detect image format from content rather than filename, supporting multiband GeoTIFFs."""
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
            return str(image.format or "").upper()
    except Exception as pil_exc:
        # Multiband 16-bit / float GeoTIFFs are unreadable by Pillow but valid for rasterio
        if data[:4] in {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}:
            try:
                import rasterio

                with rasterio.MemoryFile(data) as memory:
                    with memory.open() as src:
                        if src.count >= 1 and src.width > 0 and src.height > 0:
                            return "TIFF"
            except Exception:
                pass
        raise ValidationError("CORRUPT_IMAGE", "The uploaded file is corrupt or unreadable") from pil_exc


def read_exif_location(image: Image.Image) -> dict[str, float] | None:
    """Read GPS latitude and longitude from EXIF metadata."""
    exif = image.getexif()
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo) if hasattr(exif, "get_ifd") else None
    if not gps:
        return None
    gps_map = {ExifTags.TAGS.get(k, k): v for k, v in gps.items()}
    lat_ref = gps_map.get("GPSLatitudeRef", gps.get(1, "N"))
    lon_ref = gps_map.get("GPSLongitudeRef", gps.get(3, "E"))
    lat = gps_map.get("GPSLatitude", gps.get(2))
    lon = gps_map.get("GPSLongitude", gps.get(4))
    if lat is None or lon is None:
        return None

    def convert(values: Any) -> float:
        return float(values[0]) + float(values[1]) / 60 + float(values[2]) / 3600

    latitude = convert(lat) * (-1 if lat_ref == "S" else 1)
    longitude = convert(lon) * (-1 if lon_ref == "W" else 1)
    return {"latitude": latitude, "longitude": longitude}


def load_rgb(data: bytes, max_side_px: int, min_side_px: int) -> tuple[np.ndarray, dict[str, int], dict[str, float] | None]:
    """Load an RGB image, orient it, validate it, and downscale it."""
    if not data:
        raise ValidationError("CORRUPT_IMAGE", "The uploaded file is empty")
    fmt = detect_format(data)
    if fmt not in {"JPEG", "PNG", "TIFF"}:
        raise ValidationError("UNSUPPORTED_FORMAT", "Only JPEG, PNG, TIFF, and GeoTIFF are accepted")
    try:
        with Image.open(BytesIO(data)) as opened:
            opened.load()
            exif_location = read_exif_location(opened)
            if opened.mode in {"1", "L", "I", "I;16", "F"}:
                raise ValidationError("GRAYSCALE_IMAGE", "Grayscale images are not accepted; colour is required")
            oriented = ImageOps.exif_transpose(opened).convert("RGB")
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError("CORRUPT_IMAGE", "The uploaded file is corrupt or unreadable") from exc

    original_width, original_height = oriented.size
    if min(original_width, original_height) < min_side_px:
        raise ValidationError("IMAGE_TOO_SMALL", f"Image shorter side must be at least {min_side_px} pixels")
    longest = max(original_width, original_height)
    if longest > max_side_px:
        scale = max_side_px / longest
        oriented = oriented.resize((round(original_width * scale), round(original_height * scale)), Image.Resampling.LANCZOS)
    rgb = np.asarray(oriented, dtype=np.uint8).copy()
    height, width = rgb.shape[:2]
    if min(width, height) < min_side_px:
        raise ValidationError("IMAGE_TOO_SMALL", f"Processed image shorter side must be at least {min_side_px} pixels")
    return rgb, {"original_width": original_width, "original_height": original_height,
                 "processed_width": width, "processed_height": height}, exif_location
