"""Segmentation metrics that exclude explicitly unlabeled pixels."""

from typing import Any

import numpy as np

from . import CLASS_NAMES
from .dataset import IGNORE_CLASS_ID


def segmentation_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    class_count: int = len(CLASS_NAMES),
) -> dict[str, Any]:
    """Compute confusion matrix, per-class scores, mIoU, and coverage error."""
    truth_array = np.asarray(truth)
    prediction_array = np.asarray(prediction)
    if truth_array.shape != prediction_array.shape:
        raise ValueError("Truth and prediction shapes must match")
    if not np.issubdtype(truth_array.dtype, np.number) or not np.issubdtype(
        prediction_array.dtype, np.number
    ):
        raise ValueError("Truth and prediction arrays must be numeric")
    if class_count != len(CLASS_NAMES):
        raise ValueError(f"class_count must be {len(CLASS_NAMES)}")
    if not np.isfinite(truth_array).all() or not np.isfinite(prediction_array).all():
        raise ValueError("Truth and prediction arrays must contain finite values")
    if np.any(truth_array != np.floor(truth_array)) or np.any(
        prediction_array != np.floor(prediction_array)
    ):
        raise ValueError("Truth and prediction class IDs must be integers")
    invalid_truth = (truth_array != IGNORE_CLASS_ID) & (
        (truth_array < 0) | (truth_array >= class_count)
    )
    if np.any(invalid_truth):
        raise ValueError("Truth contains invalid class IDs")
    valid = (truth_array != IGNORE_CLASS_ID) & (truth_array >= 0) & (truth_array < class_count)
    if not np.any(valid):
        raise ValueError("No valid labeled pixels to evaluate")
    y_true = truth_array[valid].astype(np.int64)
    y_pred = prediction_array[valid].astype(np.int64)
    if np.any((y_pred < 0) | (y_pred >= class_count)):
        raise ValueError("Predictions contain invalid class IDs")
    confusion = np.bincount(
        y_true * class_count + y_pred, minlength=class_count * class_count
    ).reshape(class_count, class_count)
    true_count = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    true_positive = np.diag(confusion)
    denominator = true_count + predicted_count - true_positive
    iou = np.divide(true_positive, denominator, out=np.zeros(class_count, dtype=float),
                    where=denominator > 0)
    precision = np.divide(true_positive, predicted_count, out=np.zeros(class_count, dtype=float),
                          where=predicted_count > 0)
    recall = np.divide(true_positive, true_count, out=np.zeros(class_count, dtype=float),
                       where=true_count > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(class_count, dtype=float), where=(precision + recall) > 0)
    vegetation_truth = np.isin(y_true, (1, 2, 3))
    vegetation_prediction = np.isin(y_pred, (1, 2, 3))
    true_coverage = float(np.mean(vegetation_truth) * 100.0)
    predicted_coverage = float(np.mean(vegetation_prediction) * 100.0)
    return {
        "confusion_matrix": confusion.tolist(),
        "per_class": {
            CLASS_NAMES[index]: {
                "iou": float(iou[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index in range(class_count)
        },
        "mean_iou": float(np.mean(iou[denominator > 0])),
        "true_vegetation_coverage_pct": true_coverage,
        "predicted_vegetation_coverage_pct": predicted_coverage,
        "coverage_error_pp": abs(predicted_coverage - true_coverage),
    }


def binary_iou(truth: np.ndarray, prediction: np.ndarray) -> float:
    """IoU for vegetation versus non-vegetation on valid annotation pixels."""
    truth_array, prediction_array = np.asarray(truth), np.asarray(prediction)
    if truth_array.shape != prediction_array.shape:
        raise ValueError("Truth and prediction shapes must match")
    if (
        not np.issubdtype(truth_array.dtype, np.number)
        or not (
            np.issubdtype(prediction_array.dtype, np.number)
            or np.issubdtype(prediction_array.dtype, np.bool_)
        )
    ):
        raise ValueError("Truth and prediction arrays must be numeric")
    if not np.isfinite(truth_array).all() or not np.isfinite(prediction_array).all():
        raise ValueError("Truth and prediction arrays must contain finite values")
    if np.any(truth_array != np.floor(truth_array)) or np.any(
        prediction_array != np.floor(prediction_array)
    ):
        raise ValueError("Truth and prediction class IDs must be integers")
    invalid_truth = (truth_array != IGNORE_CLASS_ID) & (
        (truth_array < 0) | (truth_array > 3)
    )
    if np.any(invalid_truth):
        raise ValueError("Truth contains invalid class IDs")
    if np.any((prediction_array != 0) & (prediction_array != 1)):
        raise ValueError("Binary vegetation predictions must contain only 0 or 1")
    valid = truth_array != IGNORE_CLASS_ID
    target = np.isin(truth_array[valid], (1, 2, 3))
    predicted = np.asarray(prediction_array[valid], dtype=bool)
    union = np.count_nonzero(target | predicted)
    return float(np.count_nonzero(target & predicted) / union) if union else 1.0
