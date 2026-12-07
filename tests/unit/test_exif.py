from io import BytesIO

from PIL import Image

from prisehat_green.core.io import read_exif_location


def test_exif_location_missing() -> None:
    out = BytesIO()
    Image.new("RGB", (128, 128), (255, 255, 255)).save(out, "JPEG")
    out.seek(0)
    with Image.open(out) as image:
        assert read_exif_location(image) is None
