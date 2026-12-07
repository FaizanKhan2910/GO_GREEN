"""Generate a structured synthetic sample test dataset for reproducible pipeline verification.

NOTE: These images are deterministic synthetic scenes (textured foliage patches, urban concrete,
dry foliage, cyan-painted non-vegetation, shadows, and low-resolution scenes) intended strictly
for pipeline smoke verification and evaluation-harness testing—NOT as real-world accuracy evidence.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _textured_patch(rng: np.random.Generator, shape: tuple[int, int], base_rgb: tuple[int, int, int], noise: int = 18) -> np.ndarray:
    h, w = shape
    arr = np.full((h, w, 3), base_rgb, dtype=np.int16)
    arr += rng.integers(-noise, noise + 1, size=(h, w, 3), dtype=np.int16)
    return np.clip(arr, 0, 255).astype(np.uint8)


def create_sample_dataset(root: str | Path = "data/sample_dataset") -> Path:
    """Write synthetic multi-scene test images, ground-truth masks, and dataset.json."""
    base = Path(root)
    images_dir = base / "images"
    masks_dir = base / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    scenes: dict[str, str] = {}

    # 1. Mixed multi-canopy park scene (3 separated foliage patches on concrete/soil)
    img1 = _textured_patch(rng, (256, 256), (138, 136, 134), noise=8)
    mask1 = np.zeros((256, 256), dtype=np.uint8)
    for (cx, cy, rad, col) in ((64, 68, 38, (34, 138, 42)), (185, 75, 42, (28, 122, 36)), (120, 190, 44, (58, 152, 52))):
        yy, xx = np.ogrid[:256, :256]
        circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2
        patch = _textured_patch(rng, (256, 256), col, noise=22)
        img1[circle] = patch[circle]
        mask1[circle] = 1
    Image.fromarray(img1).save(images_dir / "mixed_park_canopies.png")
    Image.fromarray(mask1).save(masks_dir / "mixed_park_canopies.png")
    scenes["mixed_park_canopies"] = "mixed_vegetation"

    # 2. High vegetation dense canopy
    img2 = _textured_patch(rng, (256, 256), (30, 132, 38), noise=24)
    mask2 = np.ones((256, 256), dtype=np.uint8)
    img2[210:, :] = _textured_patch(rng, (46, 256), (130, 128, 126), noise=7)
    mask2[210:, :] = 0
    Image.fromarray(img2).save(images_dir / "high_vegetation_canopy.png")
    Image.fromarray(mask2).save(masks_dir / "high_vegetation_canopy.png")
    scenes["high_vegetation_canopy"] = "high_vegetation"

    # 3. Urban concrete/road with minimal roadside planter
    img3 = _textured_patch(rng, (256, 256), (125, 128, 132), noise=9)
    mask3 = np.zeros((256, 256), dtype=np.uint8)
    img3[180:220, 30:100] = _textured_patch(rng, (40, 70), (42, 136, 46), noise=20)
    mask3[180:220, 30:100] = 2
    Image.fromarray(img3).save(images_dir / "urban_road_planter.png")
    Image.fromarray(mask3).save(masks_dir / "urban_road_planter.png")
    scenes["urban_road_planter"] = "urban_low_vegetation"

    # 4. Green painted / cyan non-vegetation challenge alongside real foliage
    img4 = _textured_patch(rng, (256, 256), (140, 140, 142), noise=6)
    mask4 = np.zeros((256, 256), dtype=np.uint8)
    # Cyan-painted wall (non-vegetation)
    img4[20:110, 20:110] = (30, 175, 172)
    # Textured foliage patch (vegetation)
    cv2.circle(mask4, (185, 165), 48, 1, -1)
    foliage = _textured_patch(rng, (256, 256), (36, 138, 42), noise=22)
    img4[mask4 == 1] = foliage[mask4 == 1]
    Image.fromarray(img4).save(images_dir / "non_veg_cyan_paint_challenge.png")
    Image.fromarray(mask4).save(masks_dir / "non_veg_cyan_paint_challenge.png")
    scenes["non_veg_cyan_paint_challenge"] = "green_non_vegetation_objects"

    # 5. Low-resolution (96x96) shadowed scene
    img5 = _textured_patch(rng, (96, 96), (30, 32, 36), noise=5)
    mask5 = np.zeros((96, 96), dtype=np.uint8)
    img5[16:80, 16:60] = _textured_patch(rng, (64, 44), (28, 96, 32), noise=14)
    mask5[16:80, 16:60] = 2
    Image.fromarray(img5).save(images_dir / "low_res_shadowed.png")
    Image.fromarray(mask5).save(masks_dir / "low_res_shadowed.png")
    scenes["low_res_shadowed"] = "low_resolution_shadowed"

    manifest = {
        "dataset_version": "synthetic-smoke-v1",
        "is_real_world_ground_truth": False,
        "note": "Synthetic sample scenes for reproducible pipeline & evaluation harness verification only.",
        "scene_types": scenes,
    }
    (base / "dataset.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return base


if __name__ == "__main__":
    out = create_sample_dataset()
    print(f"Created sample dataset at {out}")
