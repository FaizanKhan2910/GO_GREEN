import numpy as np

from prisehat_green.core.pipeline import _reflectance


def test_uint8_uint16_float_scaling() -> None:
    u8 = np.array([0, 128, 255], dtype=np.uint8)
    u16 = np.array([0, 5000, 10000], dtype=np.uint16)
    f = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    assert np.max(_reflectance(u8, u8.dtype)) <= 0.03
    assert np.isclose(_reflectance(u16, u16.dtype)[1], 0.5)
    assert np.isclose(_reflectance(f, f.dtype)[1], 0.5)
