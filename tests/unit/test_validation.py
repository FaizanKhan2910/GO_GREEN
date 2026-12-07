import pytest

from prisehat_green.core.validate import ValidationError, validate_coordinates


def test_coordinates() -> None:
    assert validate_coordinates(19.07, 72.87) == []
    assert validate_coordinates(0, 0) == ["OUTSIDE_MUMBAI"]


def test_invalid_coordinates() -> None:
    with pytest.raises(ValidationError):
        validate_coordinates(91, 72)
