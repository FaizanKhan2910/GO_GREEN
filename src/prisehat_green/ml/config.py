"""Configuration models for dataset, training, and inference."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MLConfig:
    """Controls deterministic classical segmentation and its acceptance policy."""

    enabled: bool = False
    model_path: Path = Path("src/prisehat_green/ml/weights/random_forest.joblib")
    dataset_root: Path = Path("data/vegetation")
    random_seed: int = 42
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    max_pixels_per_image: int = 50000
    tile_rows: int = 128
    max_side_px: int = 2048
    n_estimators: int = 250
    max_depth: int | None = 24
    min_samples_leaf: int = 2
    n_jobs: int = -1
    gray_world_white_balance: bool = False
    morphology_open_kernel: int = 0
    morphology_close_kernel: int = 0
    minimum_component_pixels: int = 0
    minimum_test_mean_iou: float = 0.80
    maximum_coverage_error_pp: float = 5.0
    maximum_scene_iou_regression_pp: float = 0.05

    @classmethod
    def from_mapping(cls, values: dict[str, object] | None = None) -> "MLConfig":
        """Create validated settings from YAML-compatible values."""
        values = values or {}
        known = {field.name for field in cls.__dataclass_fields__.values()}
        selected = {name: value for name, value in values.items() if name in known}
        for key in ("model_path", "dataset_root"):
            if key in selected:
                selected[key] = Path(str(selected[key]))
        config = cls(**selected)  # type: ignore[arg-type]
        project_root = Path(__file__).resolve().parents[3]
        for key in ("model_path", "dataset_root"):
            value = getattr(config, key)
            if not value.is_absolute():
                object.__setattr__(config, key, project_root / value)
        if not 0 < config.train_fraction < 1:
            raise ValueError("ML train_fraction must be between 0 and 1")
        if not 0 < config.validation_fraction < 1 or not 0 < config.test_fraction < 1:
            raise ValueError("ML validation and test fractions must be between 0 and 1")
        if abs(config.train_fraction + config.validation_fraction + config.test_fraction - 1) > 1e-6:
            raise ValueError("ML split fractions must sum to 1")
        if config.max_pixels_per_image < 1 or config.tile_rows < 1 or config.max_side_px < 1:
            raise ValueError("ML sampling and tile sizes must be positive")
        for kernel in (config.morphology_open_kernel, config.morphology_close_kernel):
            if kernel < 0 or (kernel > 0 and kernel % 2 == 0):
                raise ValueError("ML morphology kernel sizes must be zero or positive odd numbers")
        if config.minimum_component_pixels < 0:
            raise ValueError("ML minimum_component_pixels must be non-negative")
        if not 0.80 <= config.minimum_test_mean_iou <= 1:
            raise ValueError("ML minimum_test_mean_iou must be in [0.80, 1]")
        if not 0 <= config.maximum_coverage_error_pp <= 5:
            raise ValueError("ML maximum_coverage_error_pp must be in [0, 5]")
        if not 0 <= config.maximum_scene_iou_regression_pp <= 0.05:
            raise ValueError("ML maximum_scene_iou_regression_pp must be in [0, 0.05]")
        return config
