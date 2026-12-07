from prisehat_green import __version__
from prisehat_green.core.config import load_config


def test_package_version() -> None:
    assert __version__ == "1.0.0"


def test_default_config_loads() -> None:
    config = load_config()
    assert config["processing"]["max_side_px"] == 2048
