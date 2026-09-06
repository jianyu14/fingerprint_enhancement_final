# Shared Core Functional Requirement 3: OBJECT DETECTION
# Team component (shared core)
# Spec wording: "Perform accurate bounding box and object contour detection."
# Topic 3 scope: "isolating ridge structures for accurate feature analysis."
"""Detection of the fingerprint region and of the individual ridge structures.

Two levels of detection are provided.

Foreground detection returns the outer contour and bounding box of the
fingerprint impression. It reads the region mask that stage 4 has already
produced rather than segmenting the image a second time: the mask is built
from ridge-structure features and is measurably more accurate than a
standalone variance threshold, and detecting from it also guarantees that the
box drawn for the user is the region the system actually enhanced.

Ridge-structure detection operates on the binary ridge map and returns the
contour, bounding box and shape properties of each ridge segment, which is
what the topic scope means by isolating ridge structures for feature analysis.
"""

import cv2
import numpy as np

from ..config import DetectionConfig


def detect_foreground(mask: np.ndarray) -> dict:
    """Contour, bounding box and area of the detected print region.

    Returns the outer contour, the bounding box as (x, y, w, h), the area in
    pixels and the fraction of the frame the print occupies.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        height, width = mask.shape
        return {"contour": None, "bbox": (0, 0, width, height),
                "area_px": 0.0, "area_ratio": 0.0}

    largest = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(largest)
    area = float(cv2.contourArea(largest))
    return {"contour": largest, "bbox": (x, y, width, height),
            "area_px": area, "area_ratio": area / float(mask.size)}


def detect_ridge_structures(binary: np.ndarray, cfg: DetectionConfig) -> list:
    """Detect the connected ridge groups in a binary ridge map.

    One object is a set of ridge pixels connected to one another, NOT a single
    ridge. Ridges that touch anywhere - and in a fingerprint they routinely do,
    at bifurcations and at the print boundary - are returned as one object. On
    a typical DB1 capture the largest object holds about a fifth of the ridge
    ink; on a merged thermal capture it can hold three quarters. Separating the
    individual ridges would need skeletonisation and splitting at bifurcations,
    which is minutiae extraction and outside the scope of this system.

    The input carries dark ridges on a light background, matching the output
    convention of stage 4. Returns per-object properties sorted by descending
    area.
    """
    ridges = cv2.bitwise_not(binary)              # ridges become foreground
    contours, _ = cv2.findContours(ridges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    objects = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < cfg.min_ridge_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        perimeter = float(cv2.arcLength(contour, True))
        extent = area / float(width * height) if width * height else 0.0
        objects.append({"bbox": (x, y, width, height), "area_px": area,
                        "perimeter_px": perimeter, "extent": extent,
                        "contour": contour})
    objects.sort(key=lambda item: item["area_px"], reverse=True)
    return objects[:cfg.max_objects]


def summarise_objects(objects: list, pixel_size_mm: float) -> dict:
    """Aggregate ridge-object properties, converted to physical units."""
    if not objects:
        return {"count": 0, "mean_area_mm2": 0.0,
                "mean_perimeter_mm": 0.0, "mean_extent": 0.0}
    areas = np.array([o["area_px"] for o in objects], dtype=np.float64)
    perimeters = np.array([o["perimeter_px"] for o in objects],
                          dtype=np.float64)
    extents = np.array([o["extent"] for o in objects], dtype=np.float64)
    return {
        "count": len(objects),
        "mean_area_mm2": float(areas.mean() * pixel_size_mm ** 2),
        "mean_perimeter_mm": float(perimeters.mean() * pixel_size_mm),
        "mean_extent": float(extents.mean()),
    }


def ridge_shape(denoised: np.ndarray, binary: np.ndarray, region: np.ndarray,
                cfg: DetectionConfig, pixel_size_mm: float) -> dict:
    """Measure how ridge-like the detected objects are, before and after.

    Extent is the share of an object's bounding box that the object fills. An
    object is a connected group of ridges: while the ridges are separated the
    group is a network of thin strokes and fills little of its box, and as they
    merge it becomes a solid mass that fills most of it. Lower extent therefore
    means the ridges are still distinct from one another.

    This is what the object detection contributes to the evaluation, and it is
    not measurable by any of the four no-reference quality metrics: those read
    gradient direction and filter response, neither of which says whether the
    ridges are actually separated from one another. It is measured over the
    same region twice - on a plain Otsu binarisation of the capture, and on the
    system's own binary ridge map - so the comparison is like for like.

    Object COUNT is deliberately not reported as a quality figure. Its
    direction is not consistent: a dry capture over-fragments, so enhancement
    lowers the count, while a thermal capture binarises into a few merged
    masses, so enhancement raises it. Extent moves the same way on both.
    """
    inside = region > 0
    values = denoised[inside]
    if values.size == 0:
        return {"extent_before": 0.0, "extent_after": 0.0,
                "count_before": 0, "count_after": 0, "mean_area_mm2": 0.0}

    threshold, _ = cv2.threshold(values.reshape(-1, 1), 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    naive = np.where(denoised >= threshold, 255, 0).astype(np.uint8)

    def measure(image):
        scoped = np.where(inside, image, 255).astype(np.uint8)
        return summarise_objects(detect_ridge_structures(scoped, cfg),
                                 pixel_size_mm)

    def largest_share(image):
        scoped = np.where(inside, image, 255).astype(np.uint8)
        objects = detect_ridge_structures(scoped, cfg)
        if not objects:
            return 100.0
        areas = np.array([o["area_px"] for o in objects], dtype=np.float64)
        return float(100.0 * areas.max() / max(areas.sum(), 1.0))

    before, after = measure(naive), measure(binary)
    return {"extent_before": before["mean_extent"],
            "extent_after": after["mean_extent"],
            "count_before": before["count"], "count_after": after["count"],
            "mean_area_mm2": after["mean_area_mm2"],
            # Context rather than a quality figure: it shows when one merged
            # mass dominates the print, which the mean over objects hides.
            # Not reported as a metric because its direction is inconsistent -
            # it falls on 100% of DB3 images but only 48% of DB4's.
            "largest_share_after": largest_share(binary)}


def draw_detections(image: np.ndarray, foreground: dict,
                    objects: list = None, max_draw: int = 60) -> np.ndarray:
    """Render the print contour, its bounding box, and the ridge boxes."""
    canvas = (cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
              if image.ndim == 2 else image.copy())
    if objects:
        for obj in objects[:max_draw]:
            x, y, width, height = obj["bbox"]
            cv2.rectangle(canvas, (x, y), (x + width, y + height),
                          (0, 170, 255), 1)
    if foreground.get("contour") is not None:
        cv2.drawContours(canvas, [foreground["contour"]], -1, (0, 200, 0), 2)
    x, y, width, height = foreground["bbox"]
    cv2.rectangle(canvas, (x, y), (x + width, y + height), (255, 0, 0), 2)
    return canvas
