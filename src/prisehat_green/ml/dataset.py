"""Image-level dataset discovery, annotation validation, and reproducible splits."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import CLASS_NAMES
from .config import MLConfig
from .preprocessing import preprocess_pair

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MASK_SUFFIXES = {".png", ".tif", ".tiff"}
IGNORE_CLASS_ID = 255


@dataclass(frozen=True)
class ImageMaskPair:
    """Paths and optional scene label for one independent image/mask sample."""

    image_path: Path
    annotation_path: Path
    annotation_format: str
    scene_type: str | None = None


@dataclass(frozen=True)
class DatasetSplit:
    """Image-level dataset split; source images never cross partitions."""

    train: tuple[ImageMaskPair, ...]
    validation: tuple[ImageMaskPair, ...]
    test: tuple[ImageMaskPair, ...]


@dataclass(frozen=True)
class LoadedPair:
    """Decoded, aligned training sample."""

    pair: ImageMaskPair
    rgb: np.ndarray
    mask: np.ndarray


def discover_pairs(dataset_root: str | Path) -> tuple[list[ImageMaskPair], str]:
    """Find images under images/ and matching class masks or LabelMe JSON under masks/."""
    root = Path(dataset_root)
    image_dir, mask_dir = root / "images", root / "masks"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise ValueError(f"Dataset must contain {image_dir} and {mask_dir}")
    manifest_path = root / "dataset.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("dataset.json must be a JSON object")
        manifest = loaded
    version = str(manifest.get("dataset_version") or "unversioned")
    scene_types = manifest.get("scene_types", {})
    if not isinstance(scene_types, dict):
        raise ValueError("dataset.json scene_types must map image stems to scene labels")

    images = sorted(path for path in image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No supported images found in {image_dir}")
    pairs: list[ImageMaskPair] = []
    used_annotations: set[Path] = set()
    for image_path in images:
        mask_candidates = [
            path for path in (mask_dir / f"{image_path.stem}.png",
                              mask_dir / f"{image_path.stem}.tif",
                              mask_dir / f"{image_path.stem}.tiff",
                              mask_dir / f"{image_path.stem}.json")
            if path.is_file()
        ]
        if len(mask_candidates) != 1:
            raise ValueError(
                f"Expected exactly one mask or LabelMe JSON for {image_path.name}; "
                f"found {len(mask_candidates)}"
            )
        annotation_path = mask_candidates[0]
        used_annotations.add(annotation_path)
        scene = scene_types.get(image_path.stem)
        if scene is not None and not isinstance(scene, str):
            raise ValueError(f"Scene type for {image_path.stem} must be a string")
        pairs.append(ImageMaskPair(
            image_path=image_path,
            annotation_path=annotation_path,
            annotation_format="labelme" if annotation_path.suffix.lower() == ".json" else "mask",
            scene_type=scene,
        ))
    extras = sorted(path.name for path in mask_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in MASK_SUFFIXES | {".json"}
                    and path not in used_annotations)
    if extras:
        raise ValueError(f"Annotation files have no matching image: {', '.join(extras)}")
    return pairs, version


def load_pair(
    pair: ImageMaskPair,
    max_side_px: int | None = 2048,
    gray_world_white_balance: bool = False,
) -> LoadedPair:
    """Load and validate one aligned RGB/class-mask pair."""
    try:
        with Image.open(pair.image_path) as source:
            source.load()
            oriented = ImageOps.exif_transpose(source).convert("RGB")
            rgb = np.asarray(oriented, dtype=np.uint8).copy()
    except Exception as exc:
        raise ValueError(f"Corrupt image {pair.image_path}: {exc}") from exc

    rgb_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
    mask = (_load_labelme_mask(pair.annotation_path, rgb_shape)
            if pair.annotation_format == "labelme" else _load_class_mask(pair.annotation_path))
    if rgb.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Image/mask dimensions differ for {pair.image_path.name}: "
            f"{rgb.shape[:2]} != {mask.shape[:2]}"
        )
    invalid = ~np.isin(mask, (0, 1, 2, 3, IGNORE_CLASS_ID))
    if np.any(invalid):
        values = np.unique(mask[invalid]).tolist()
        raise ValueError(f"Invalid class IDs in {pair.annotation_path.name}: {values}")
    if not np.any(mask != IGNORE_CLASS_ID):
        raise ValueError(f"Mask {pair.annotation_path.name} contains no labeled pixels")
    rgb, mask = preprocess_pair(rgb, mask, max_side_px, gray_world_white_balance)
    return LoadedPair(pair, rgb, mask)


def _load_class_mask(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as source:
            source.load()
            if source.mode not in {"L", "P", "I", "I;16", "1"}:
                raise ValueError(f"Mask {path.name} must be a single-channel class-ID image")
            mask = np.asarray(source)
    except Exception as exc:
        raise ValueError(f"Corrupt or unreadable mask {path}: {exc}") from exc
    if mask.ndim != 2:
        raise ValueError(f"Mask {path.name} must be a single-channel class-ID image")
    if mask.dtype != np.uint8 and int(mask.max(initial=0)) > 255:
        raise ValueError(f"Mask {path.name} contains values outside 8-bit class IDs")
    return mask.astype(np.uint8, copy=True)


def _load_labelme_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    try:
        annotation = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid LabelMe JSON {path}: {exc}") from exc
    if not isinstance(annotation, dict) or not isinstance(annotation.get("shapes"), list):
        raise ValueError(f"LabelMe JSON {path.name} must contain a shapes array")
    labels = {name: index for index, name in enumerate(CLASS_NAMES)}
    labels.update({
        "non-vegetation": 0, "nonvegetation": 0, "healthy": 1,
        "sparse": 2, "dry": 3,
    })
    mask = np.zeros(shape, dtype=np.uint8)
    for item in annotation.get("shapes", []):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid shape entry in {path.name}")
        label = str(item.get("label", "")).strip().lower().replace(" ", "_")
        class_id = labels.get(label)
        if class_id is None:
            raise ValueError(f"Unsupported LabelMe label {item.get('label')!r} in {path.name}")
        points = np.asarray(item.get("points", []), dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(f"Invalid polygon in {path.name}")
        polygon = np.rint(points).astype(np.int32)
        cv2.fillPoly(mask, [polygon], color=(class_id,))
    return mask


def split_by_image(pairs: list[ImageMaskPair], config: MLConfig) -> DatasetSplit:
    """Split whole images reproducibly, retaining at least one image per partition."""
    if len(pairs) < 3:
        raise ValueError("At least three labeled images are required for train/validation/test splits")
    rng = np.random.default_rng(config.random_seed)
    order = rng.permutation(len(pairs))
    fractions = np.asarray(
        [config.train_fraction, config.validation_fraction, config.test_fraction],
        dtype=np.float64,
    )
    exact_counts = fractions * len(pairs)
    counts = np.floor(exact_counts).astype(int)
    for index in np.argsort(-(exact_counts - counts), kind="stable")[:len(pairs) - int(counts.sum())]:
        counts[index] += 1
    for index in (1, 2):
        if counts[index] == 0:
            donor = int(np.argmax(counts))
            if counts[donor] <= 1:
                raise ValueError(
                    "Not enough images for independent train, validation, and test splits"
                )
            counts[donor] -= 1
            counts[index] = 1
    train_count, validation_count, test_count = (int(count) for count in counts)
    if train_count == 0:
        raise ValueError("Not enough images for an independent training split")
    test_ids = order[:test_count]
    validation_ids = order[test_count:test_count + validation_count]
    train_ids = order[test_count + validation_count:test_count + validation_count + train_count]
    return DatasetSplit(
        train=tuple(pairs[int(index)] for index in train_ids),
        validation=tuple(pairs[int(index)] for index in validation_ids),
        test=tuple(pairs[int(index)] for index in test_ids),
    )
