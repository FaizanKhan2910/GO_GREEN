from io import BytesIO

import numpy as np
import rasterio
from rasterio.transform import from_origin

from prisehat_green.core.pipeline import analyse_multispectral


def test_geotiff_ndvi_pipeline() -> None:
    out = BytesIO()
    profile = {"driver": "GTiff", "height": 32, "width": 32, "count": 4,
               "dtype": "uint16", "crs": "EPSG:3857", "transform": from_origin(0, 32, 1, 1)}
    with rasterio.open(out, "w+", **profile) as dst:
        dst.write(np.full((32, 32), 1000, dtype=np.uint16), 3)
        dst.write(np.full((32, 32), 5000, dtype=np.uint16), 4)
        dst.write(np.zeros((32, 32), dtype=np.uint16), 1)
        dst.write(np.zeros((32, 32), dtype=np.uint16), 2)
    _, result, index, mask = analyse_multispectral(out.getvalue(), 3, 4)
    assert np.isclose(index[0, 0], 0.6666667)
    assert result["method"]["is_true_ndvi"] is True
    assert "green_area_m2" in result["metrics"]
    assert mask.shape == (32, 32)


def test_multispectral_missing_band() -> None:
    import pytest
    from prisehat_green.core.validate import ValidationError
    out = BytesIO()
    with rasterio.open(out, "w", driver="GTiff", height=8, width=8, count=2, dtype="uint16") as dst:
        dst.write(np.zeros((8, 8), dtype=np.uint16), 1)
        dst.write(np.zeros((8, 8), dtype=np.uint16), 2)
    with pytest.raises(ValidationError) as error:
        analyse_multispectral(out.getvalue(), 3, 4)
    assert error.value.code == "BAND_MISSING"
