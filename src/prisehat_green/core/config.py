"""Configuration loading for Prisehat Green."""

from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and return the YAML configuration."""
    config_path = Path(path) if path else Path(__file__).resolve().parents[3] / "config" / "default.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a mapping")
    return data
