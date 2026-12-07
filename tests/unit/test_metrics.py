import numpy as np
import pytest

from prisehat_green.core.metrics import calculate_metrics, ndvi_density
from prisehat_green.core.validate import ValidationError


def test_metrics_and_density() -> None:
    index = np.array([[0.25, 0.45], [0.70, np.nan]], dtype=np.float32)
    mask = np.array([[True, True], [True, False]])
    valid = np.isfinite(index)
    result = calculate_metrics(index, mask, valid, {"sparse": 33.3, "moderate": 33.3, "dense": 33.4})
    assert result["valid_pixels"] == 3
    assert result["green_pixels"] == 3
    assert ndvi_density(index, mask, {"veg_threshold": 0.20, "bands": {"sparse_max": 0.40, "moderate_max": 0.60}})["dense"] == 33.3


def test_no_valid_pixels() -> None:
    with pytest.raises(ValidationError) as error:
        calculate_metrics(np.full((2, 2), np.nan), np.zeros((2, 2), bool), np.zeros((2, 2), bool), {})
    assert error.value.code == "NO_VALID_PIXELS"
