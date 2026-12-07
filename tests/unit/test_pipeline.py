from io import BytesIO

import numpy as np
from PIL import Image

from prisehat_green.core.pipeline import analyse_rgb


def rgb_bytes(rgb: np.ndarray) -> bytes:
    out = BytesIO()
    Image.fromarray(rgb, "RGB").save(out, "PNG")
    return out.getvalue()


def test_rgb_pipeline_pure_green() -> None:
    rgb = np.full((128, 128, 3), (20, 180, 20), dtype=np.uint8)
    original, result, index, mask = analyse_rgb(rgb_bytes(rgb))
    assert original.shape == (128, 128, 3)
    assert result["metrics"]["coverage_pct"] >= 95
    assert index.shape == mask.shape


def test_rgb_pipeline_half() -> None:
    rgb = np.full((128, 128, 3), (128, 128, 128), dtype=np.uint8)
    rgb[:, :64] = (20, 180, 20)
    _, result, _, _ = analyse_rgb(rgb_bytes(rgb))
    assert 45 <= result["metrics"]["coverage_pct"] <= 55
