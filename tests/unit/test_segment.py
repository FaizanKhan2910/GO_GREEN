import numpy as np

from prisehat_green.core.config import load_config
from prisehat_green.core.indices import rgb_indices
from prisehat_green.core.segment import rgb_mask


def make_rgb(colour: tuple[int, int, int], size: int = 128) -> np.ndarray:
    return np.full((size, size, 3), colour, dtype=np.uint8)


def coverage(rgb: np.ndarray) -> float:
    exg, gli, _ = rgb_indices(rgb, True)
    config = load_config()
    mask = rgb_mask(rgb, exg, gli, config)
    return 100 * np.count_nonzero(mask) / mask.size


def test_pure_colours() -> None:
    assert coverage(make_rgb((20, 180, 20))) >= 95
    for colour in [(128, 128, 128), (255, 255, 255), (0, 0, 0),
                   (220, 20, 20), (20, 20, 220), (135, 206, 235),
                   (145, 110, 55)]:
        assert coverage(make_rgb(colour)) < 10


def test_half_green_half_grey() -> None:
    rgb = make_rgb((128, 128, 128))
    rgb[:, :64] = (20, 180, 20)
    value = coverage(rgb)
    assert 45 <= value <= 55
