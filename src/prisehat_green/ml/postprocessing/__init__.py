"""Conservative cleanup, contour extraction, and derived products for segmentation masks."""

import cv2
import numpy as np

from .. import VEGETATION_CLASS_IDS


def postprocess_classes(class_map: np.ndarray, open_kernel: int = 0,
                        close_kernel: int = 0, minimum_component_pixels: int = 0) -> np.ndarray:
    """Apply optional morphology and remove only explicitly tiny vegetation components."""
    classes = np.asarray(class_map)
    if classes.ndim != 2 or not np.isin(classes, (0, 1, 2, 3)).all():
        raise ValueError("class_map must be a 2D array containing class IDs 0..3")
    result = classes.astype(np.uint8, copy=True)
    vegetation: np.ndarray = np.isin(result, VEGETATION_CLASS_IDS).astype(np.uint8)
    for operation, kernel_size in ((cv2.MORPH_OPEN, open_kernel),
                                   (cv2.MORPH_CLOSE, close_kernel)):
        if kernel_size < 0 or (kernel_size > 0 and kernel_size % 2 == 0):
            raise ValueError("Morphology kernels must be zero or positive odd numbers")
        if kernel_size:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            vegetation = cv2.morphologyEx(vegetation, operation, kernel)
    if minimum_component_pixels < 0:
        raise ValueError("minimum_component_pixels must be non-negative")
    if minimum_component_pixels:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(vegetation, connectivity=8)
        keep = np.zeros(count, dtype=bool)
        keep[0] = True
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum_component_pixels
        vegetation = keep[labels].astype(np.uint8)
    was_vegetation = np.isin(result, VEGETATION_CLASS_IDS)
    removed = was_vegetation & (vegetation == 0)
    added = (vegetation != 0) & ~was_vegetation
    result[removed] = 0
    unassigned = added.copy()
    for _ in range(max(open_kernel, close_kernel, 1)):
        changed = False
        for class_id in VEGETATION_CLASS_IDS:
            support = cv2.dilate(
                (result == class_id).astype(np.uint8),
                np.ones((3, 3), dtype=np.uint8),
            )
            assigned = unassigned & (support != 0)
            if np.any(assigned):
                result[assigned] = class_id
                unassigned[assigned] = False
                changed = True
        if not changed:
            break
    result[unassigned] = 0
    return result


def density_classes(class_map: np.ndarray) -> np.ndarray:
    """Map vegetation classes to their density category; non-vegetation is zero."""
    classes = np.asarray(class_map)
    result = np.zeros(classes.shape, dtype=np.uint8)
    result[classes == 1] = 3
    result[classes == 2] = 1
    result[classes == 3] = 2
    return result


def extract_contours(mask: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Extract binary boundary mask and OpenCV contours for a boolean vegetation mask."""
    mask_u8 = (np.asarray(mask, dtype=bool).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    eroded = cv2.erode(mask_u8, np.ones((3, 3), dtype=np.uint8))
    boundary = (mask_u8 > 0) & (eroded == 0)
    return list(contours), boundary


__all__ = ["density_classes", "extract_contours", "postprocess_classes"]
