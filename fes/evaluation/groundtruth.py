# Evaluation support - ground truth derived from the clean reference twin.
"""Recovers a pixel-accurate ground truth for every altered image.

Each altered image in this dataset has a clean twin in ``Real/``. The
alterations were measured rather than assumed (see ``tools/measure_dataset``):

    Simple  additive noise only; pixel-aligned with the twin, correlation 0.98
    Medium  the same noise plus a rotation of +5 degrees
    Hard    dense impulse noise plus a rotation of +10 degrees

Because the rotation is a known constant, the clean twin can be rotated to
match the altered image and used as ground truth at ALL THREE levels, not only
at the unrotated Simple level. That is what makes it possible to measure
whether the enhancement reproduces the true ridge structure, rather than only
whether it looks plausible.

Two ground-truth products are derived from the twin:

    print_mask()  the true extent of the fingerprint impression, used to score
                  segmentation
    ridge_map()   the true ridge pixels, used to score ridge agreement
"""

import cv2
import numpy as np

# Rotation applied by each alteration level, in degrees, measured by a
# brute-force search that maximised the correlation against the clean twin.
# Agreement after de-rotation is 0.92 to 0.99 across the sampled prints.
LEVEL_ROTATION = {"Real": 0.0, "Simple": 0.0, "Medium": 5.0, "Hard": 10.0}

_BLOCK = 16


def rotate(image, degrees, border_value=0):
    """Rotate about the image centre, keeping the original canvas size."""
    if abs(degrees) < 1e-6:
        return image.copy()
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), degrees, 1.0)
    return cv2.warpAffine(image, matrix, (width, height),
                          flags=cv2.INTER_NEAREST if image.dtype == np.uint8
                          and image.max() <= 255 and len(np.unique(image)) <= 2
                          else cv2.INTER_LINEAR,
                          borderValue=border_value)


def print_mask(clean):
    """The true extent of the print, segmented from the CLEAN twin.

    The clean images have a quiet background - measured block standard
    deviation of 2 to 8 grey levels against a strongly textured print - so a
    straightforward block-variance threshold is reliable here. This is
    deliberately a different and simpler method from the one under test, so
    that the segmentation score is not marking the system against itself.
    """
    smoothed = cv2.medianBlur(clean, 3).astype(np.float32)
    mean = cv2.boxFilter(smoothed, -1, (_BLOCK, _BLOCK))
    mean_square = cv2.boxFilter(smoothed * smoothed, -1, (_BLOCK, _BLOCK))
    std = np.sqrt(np.maximum(mean_square - mean * mean, 0.0))

    scaled = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(scaled, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_BLOCK, _BLOCK))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, element, iterations=2)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    flood = mask.copy()
    border = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, border, (0, 0), 255)
    return mask | cv2.bitwise_not(flood)


def ridge_map(clean, mask=None):
    """The true ridge pixels of the clean twin.

    A ridge is a pixel darker than its local background. The background is
    estimated with a blur much wider than one ridge period, so the ridges
    themselves do not pull the estimate down with them. No orientation model
    is involved, which keeps this reference independent of the method being
    evaluated.
    """
    smoothed = cv2.medianBlur(clean, 3)
    background = cv2.GaussianBlur(smoothed, (0, 0), 12)
    ridges = ((background.astype(np.int16) - smoothed.astype(np.int16)) > 8)
    if mask is not None:
        ridges &= (mask > 0)
    return ridges.astype(np.uint8) * 255


def for_level(clean, level):
    """Ground-truth mask and ridge map, rotated to match an altered image.

    Returns (mask, ridges), both aligned to the altered image's pixel grid.
    """
    degrees = LEVEL_ROTATION.get(level, 0.0)
    mask = print_mask(clean)
    ridges = ridge_map(clean, mask)
    return rotate(mask, degrees, 0), rotate(ridges, degrees, 0)
