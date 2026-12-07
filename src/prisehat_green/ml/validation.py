"""Dataset-level validation before training."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from . import CLASS_NAMES
from .dataset import discover_pairs, load_pair


def validate_dataset(dataset_root: str | Path, max_side_px: int | None = None) -> dict[str, Any]:
    """Decode every pair and report annotation integrity and class pixel counts."""
    pairs, dataset_version = discover_pairs(dataset_root)
    class_counts: Counter[int] = Counter()
    image_summaries: list[dict[str, Any]] = []
    for pair in pairs:
        sample = load_pair(pair, max_side_px=max_side_px)
        unique, counts = np.unique(sample.mask, return_counts=True)
        counts_by_class = {
            CLASS_NAMES[int(class_id)]: int(count)
            for class_id, count in zip(unique, counts, strict=True)
            if int(class_id) < len(CLASS_NAMES)
        }
        class_counts.update({
            int(class_id): int(count)
            for class_id, count in zip(unique, counts, strict=True)
            if int(class_id) < len(CLASS_NAMES)
        })
        image_summaries.append({
            "image": pair.image_path.name,
            "width": int(sample.rgb.shape[1]),
            "height": int(sample.rgb.shape[0]),
            "scene_type": pair.scene_type,
            "class_pixels": counts_by_class,
        })
    return {
        "dataset_version": dataset_version,
        "image_count": len(pairs),
        "class_pixel_counts": {
            CLASS_NAMES[class_id]: class_counts[class_id] for class_id in range(4)
        },
        "missing_classes": [
            CLASS_NAMES[class_id] for class_id in range(4) if not class_counts[class_id]
        ],
        "images": image_summaries,
    }
