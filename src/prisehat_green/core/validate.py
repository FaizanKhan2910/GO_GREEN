"""Input validation helpers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ValidationError(Exception):
    """Structured application validation error."""

    code: str
    message: str


def validate_coordinates(latitude: float | None, longitude: float | None) -> list[str]:
    """Validate geographic coordinates and return warnings."""
    if latitude is not None and not -90 <= latitude <= 90:
        raise ValidationError("INVALID_COORDINATES", "Latitude must be between -90 and 90")
    if longitude is not None and not -180 <= longitude <= 180:
        raise ValidationError("INVALID_COORDINATES", "Longitude must be between -180 and 180")
    warnings: list[str] = []
    if latitude is not None and longitude is not None:
        if not (18.85 <= latitude <= 19.35 and 72.75 <= longitude <= 73.05):
            warnings.append("OUTSIDE_MUMBAI")
    return warnings


def validate_notes(notes: str | None) -> str | None:
    """Validate and truncate-free check the notes field."""
    if notes is not None and len(notes) > 500:
        raise ValidationError("INVALID_COORDINATES", "Notes must not exceed 500 characters")
    return notes
