from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from prisehat_green.core.io import detect_format, load_rgb
from prisehat_green.core.validate import ValidationError


def test_format_detection() -> None:
    out = BytesIO()
    Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8)).save(out, "JPEG")
    assert detect_format(out.getvalue()) == "JPEG"


def test_corrupt_and_small_and_grayscale() -> None:
    with pytest.raises(ValidationError) as corrupt:
        detect_format(b"bad")
    assert corrupt.value.code == "CORRUPT_IMAGE"
    small = BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(small, "PNG")
    with pytest.raises(ValidationError) as size:
        load_rgb(small.getvalue(), 2048, 64)
    assert size.value.code == "IMAGE_TOO_SMALL"
    grey = BytesIO()
    Image.fromarray(np.zeros((128, 128), dtype=np.uint8)).save(grey, "PNG")
    with pytest.raises(ValidationError) as gray:
        load_rgb(grey.getvalue(), 2048, 64)
    assert gray.value.code == "GRAYSCALE_IMAGE"
