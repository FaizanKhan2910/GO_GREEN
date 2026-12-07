
def aggregate(rgb_coverages: list[float], valid_pixels: list[int]) -> float:
    total_valid = sum(valid_pixels)
    return sum(c * v for c, v in zip(rgb_coverages, valid_pixels)) / total_valid


def test_weighted_aggregation() -> None:
    assert abs(aggregate([10.0, 30.0], [100, 300]) - 25.0) < 0.001
