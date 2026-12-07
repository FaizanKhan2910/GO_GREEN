import numpy as np

from prisehat_green.core.indices import ndvi, rgb_indices
from prisehat_green.core.score import score_coverage, score_label


def test_ndvi_values_and_invalid_denominator() -> None:
    red = np.array([[0.1, 0.5, 0.0]], dtype=np.float32)
    nir = np.array([[0.5, 0.5, 0.0]], dtype=np.float32)
    result = ndvi(red, nir)
    assert np.isclose(result[0, 0], 0.6666667)
    assert result[0, 1] == 0
    assert np.isnan(result[0, 2])


def test_rgb_indices_are_numbers() -> None:
    rgb = np.full((16, 16, 3), [20, 180, 20], dtype=np.uint8)
    exg, gli, vari = rgb_indices(rgb, True)
    assert exg.shape == (16, 16)
    assert np.all(np.isfinite(gli))
    assert np.all((-1 <= vari) & (vari <= 1))


def test_score_boundaries() -> None:
    cases = [(9.9, 17, "Low"), (10, 17, "Moderate"), (29.9, 50, "Moderate"),
             (30, 50, "Good"), (49.9, 83, "Good"), (50, 83, "High"),
             (60, 100, "High"), (100, 100, "High")]
    labels = {"low_max": 10, "moderate_max": 30, "good_max": 50}
    for coverage, expected_score, expected_label in cases:
        assert score_coverage(coverage, 60) == expected_score
        assert score_label(coverage, labels) == expected_label
