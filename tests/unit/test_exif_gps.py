from io import BytesIO

from PIL import Image, ExifTags

from prisehat_green.core.io import read_exif_location


def test_photo_with_gps() -> None:
    out = BytesIO()
    image = Image.new("RGB", (128, 128), (20, 180, 20))
    exif = Image.Exif()
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    gps[1] = "N"
    gps[2] = (19.0, 4.0, 36.0)
    gps[3] = "E"
    gps[4] = (72.0, 52.0, 36.0)
    exif[34853] = gps
    image.save(out, "JPEG", exif=exif)
    out.seek(0)
    with Image.open(out) as opened:
        location = read_exif_location(opened)
    assert location is not None
    assert round(location["latitude"], 4) == 19.0767
    assert round(location["longitude"], 4) == 72.8767


def test_photo_without_gps() -> None:
    out = BytesIO()
    Image.new("RGB", (128, 128), (20, 180, 20)).save(out, "JPEG")
    out.seek(0)
    with Image.open(out) as opened:
        assert read_exif_location(opened) is None
