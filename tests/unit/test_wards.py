import json
from pathlib import Path


def point_in_polygon(lon: float, lat: float, ring: list[list[float]]) -> bool:
    """Perform a ray-casting point-in-polygon check."""
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def ward_for_point(lat: float, lon: float) -> str | None:
    """Find a ward in the bundled Mumbai ward GeoJSON."""
    path = Path("src/prisehat_green/web/assets/wards.geojson")
    data = json.loads(path.read_text())
    for feature in data["features"]:
        geometry = feature["geometry"]
        if geometry["type"] == "Polygon":
            for ring in geometry["coordinates"]:
                if point_in_polygon(lon, lat, ring):
                    return str(feature["properties"]["wardName"])
    return None


def test_three_known_ward_points() -> None:
    assert ward_for_point(18.9175, 72.8250) == "Ward A (Colaba, Fort, Nariman Point)"
    assert ward_for_point(18.9525, 72.8375) == "Ward B (Dongri, Sandhurst Road, Masjid Bunder)"
    assert ward_for_point(18.9525, 72.8225) == "Ward C (Marine Lines, Kalbadevi, Bhuleshwar)"


def test_point_at_sea() -> None:
    assert ward_for_point(18.70, 72.70) is None
