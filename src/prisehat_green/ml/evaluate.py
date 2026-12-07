"""Evaluate a locally trained Random Forest on the reproducible held-out split."""

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier

from prisehat_green.core.config import load_config as load_pipeline_config

from .config import MLConfig
from .dataset import discover_pairs, split_by_image
from .train import evaluate_holdout


def evaluate_model(dataset_root: str | Path, model_path: str | Path,
                   config: MLConfig | None = None) -> dict[str, Any]:
    """Evaluate an existing model against only the dataset's held-out test images."""
    settings = config or MLConfig()
    pairs, version = discover_pairs(dataset_root)
    split = split_by_image(pairs, settings)
    model = joblib.load(model_path)
    if not isinstance(model, RandomForestClassifier):
        raise ValueError("Evaluation artifact is not a RandomForestClassifier")
    report = evaluate_holdout(model, split.test, settings, load_pipeline_config())
    report["dataset_version"] = version
    report["test_images"] = [pair.image_path.name for pair in split.test]
    return report


def main() -> None:
    """CLI entry point: python -m prisehat_green.ml.evaluate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/vegetation")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate_model(args.dataset, args.model), indent=2))


if __name__ == "__main__":
    main()
