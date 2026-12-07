"""Purge analysis directories older than configured retention."""

import shutil
import time
from pathlib import Path

from prisehat_green.core.config import load_config


def purge(root: str | Path = "storage") -> int:
    """Remove directories older than retention days."""
    config = load_config()
    retention = float(config["report"]["retention_days"])
    cutoff = time.time() - retention * 86400
    removed = 0
    base = Path(root)
    if not base.exists():
        return 0
    for child in base.iterdir():
        if child.is_dir() and child.stat().st_mtime < cutoff:
            shutil.rmtree(child)
            removed += 1
    return removed


if __name__ == "__main__":
    print(purge())
