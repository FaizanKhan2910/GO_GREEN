"""API key authentication."""

import os

from fastapi import Header

from .errors import APIError


def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    """Require one of the comma-separated API_KEYS."""
    keys = {key.strip() for key in os.getenv("API_KEYS", "").split(",") if key.strip()}
    if not x_api_key or x_api_key not in keys:
        raise APIError("UNAUTHORIZED", "Missing or wrong API key", 401)
    return x_api_key
