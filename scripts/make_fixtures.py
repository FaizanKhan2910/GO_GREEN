"""Generate synthetic fixtures for unit tests."""

from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    """Write a set of deterministic synthetic RGB fixtures."""
    out = Path("tests/fixtures")
    out.mkdir(parents=True, exist_ok=True)
    colours = {
        "green": (20, 180, 20), "grey": (128, 128, 128), "white": (255, 255, 255),
        "black": (0, 0, 0), "red": (220, 20, 20), "blue": (20, 20, 220),
        "sky_blue": (135, 206, 235), "yellow_brown": (145, 110, 55),
    }
    for name, colour in colours.items():
        Image.fromarray(np.full((128, 128, 3), colour, dtype=np.uint8), "RGB").save(out / f"{name}.png")


if __name__ == "__main__":
    main()
