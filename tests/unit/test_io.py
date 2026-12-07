from io import BytesIO

import numpy as np
from PIL import Image

from prisehat_green.core.io import load_rgb


def encode_rgb(colour: tuple[int, int, int]) -> bytes:
    data = BytesIO()
    Image.fromarray(np.full((128, 128, 3), colour, dtype=np.uint8), "RGB").save(data, "PNG")
    return data.getvalue()


def test_load_rgb_and_dimensions() -> None:
    rgb, dimensions, exif = load_rgb(encode_rgb((20, 180, 20)), 2048, 64)
    assert rgb.shape == (128, 128, 3)
    assert dimensions["original_width"] == 128
    assert exif is None
