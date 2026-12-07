"""Evaluate RGB vegetation segmentation against labeled ground-truth masks."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from prisehat_green.core.pipeline import analyse_rgb
from prisehat_green.ml.evaluation import evaluate_binary_segmentation


def evaluate(images_dir: str, annotations_dir: str, output_csv: str) -> dict[str, float | int]:
    """Calculate IoU, Dice, precision, recall, F1, pixel accuracy, and coverage error."""
    rows: list[dict[str, float | str]] = []
    for annotation_path in sorted(Path(annotations_dir).glob("*.png")):
        stem = annotation_path.stem
        image_path = next((p for p in Path(images_dir).iterdir() if p.stem == stem), None)
        if image_path is None:
            continue
        _, _, _, predicted = analyse_rgb(image_path.read_bytes())
        annotation = cv2.imread(str(annotation_path), cv2.IMREAD_GRAYSCALE)
        if annotation is None:
            continue
        annotation = cv2.resize(annotation, (predicted.shape[1], predicted.shape[0]), interpolation=cv2.INTER_NEAREST)
        truth = annotation > 0
        metrics = evaluate_binary_segmentation(truth, predicted)
        rows.append({
            "image": stem,
            "iou": metrics["iou"],
            "dice": metrics["dice"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "pixel_accuracy": metrics["pixel_accuracy"],
            "coverage_error": metrics["coverage_error_pp"],
        })
    fieldnames = ["image", "iou", "dice", "precision", "recall", "f1", "pixel_accuracy", "coverage_error"]
    with open(output_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "image_count": len(rows),
        "mean_iou": round(float(np.mean([float(r["iou"]) for r in rows])), 4) if rows else 0.0,
        "mean_dice": round(float(np.mean([float(r["dice"]) for r in rows])), 4) if rows else 0.0,
        "mean_f1": round(float(np.mean([float(r["f1"]) for r in rows])), 4) if rows else 0.0,
        "mean_pixel_accuracy": round(float(np.mean([float(r["pixel_accuracy"]) for r in rows])), 4) if rows else 0.0,
        "mean_coverage_error_pp": round(float(np.mean([float(r["coverage_error"]) for r in rows])), 2) if rows else 0.0,
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", default="accuracy.csv")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.images, args.annotations, args.output), indent=2))
