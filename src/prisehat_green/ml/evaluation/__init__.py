"""Extended segmentation evaluation metrics including Dice, pixel accuracy, and scene protocols."""

from typing import Any

import numpy as np

from ..metrics import binary_iou, segmentation_metrics


def evaluate_binary_segmentation(truth_mask: np.ndarray, predicted_mask: np.ndarray) -> dict[str, Any]:
    """Compute IoU, Dice, Precision, Recall, F1, pixel accuracy, and confusion matrix for binary masks."""
    truth = np.asarray(truth_mask, dtype=bool)
    pred = np.asarray(predicted_mask, dtype=bool)
    if truth.shape != pred.shape:
        raise ValueError("Truth and predicted masks must have matching shapes")
    tp = int(np.count_nonzero(truth & pred))
    fp = int(np.count_nonzero((~truth) & pred))
    fn = int(np.count_nonzero(truth & (~pred)))
    tn = int(np.count_nonzero((~truth) & (~pred)))
    total = max(1, tp + fp + fn + tn)
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    pixel_accuracy = (tp + tn) / total
    true_cov = float(np.mean(truth) * 100.0)
    pred_cov = float(np.mean(pred) * 100.0)
    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "pixel_accuracy": round(pixel_accuracy, 4),
        "true_coverage_pct": round(true_cov, 2),
        "predicted_coverage_pct": round(pred_cov, 2),
        "coverage_error_pp": round(abs(pred_cov - true_cov), 2),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def evaluate_multiclass_with_dice(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    """Extend core multiclass segmentation_metrics with per-class Dice and pixel accuracy."""
    base = segmentation_metrics(truth, prediction)
    confusion = np.asarray(base["confusion_matrix"], dtype=np.int64)
    total = int(confusion.sum())
    pixel_accuracy = float(np.trace(confusion) / total) if total else 0.0
    for name, scores in base["per_class"].items():
        iou = float(scores["iou"])
        scores["dice"] = float(2 * iou / (1 + iou)) if iou > 0 else 0.0
    base["pixel_accuracy"] = pixel_accuracy
    return base


__all__ = [
    "binary_iou",
    "evaluate_binary_segmentation",
    "evaluate_multiclass_with_dice",
    "segmentation_metrics",
]
