# Shared Core Functional Requirement 2: IMAGE CALIBRATION
# Team component (shared core)
# Spec wording: "Perform spatial scaling and rectification to maintain
# consistency between pixel dimensions and physical measurements."
"""Spatial scaling and the physical scale that goes with it.

Every image is placed on a common pixel grid so that measurements are
comparable across the dataset, and the physical size of a pixel is recorded
alongside it so that ridge spacing, region area and object dimensions can be
reported in millimetres rather than in pixels.

Aspect ratio is preserved
-------------------------
The previous implementation resized every image directly onto a square grid.
The captures in this dataset are 300 x 400, so that stretched the horizontal
axis by 0.96 and the vertical axis by 0.72 - a 33 per cent anisotropic
distortion. Ridge spacing then depended on ridge direction, which no single
Gabor wavelength can match, and ridges were merged in one direction while
being split in the other. Scaling is therefore uniform, with the shorter side
padded, so that a circle in the capture stays a circle on the common grid and
one pixel covers the same physical distance along both axes.
"""

import cv2
import numpy as np

from ..config import CalibrationConfig

# Padding is placed at the background level rather than at zero, so that the
# padded border is not mistaken for the black wedge left by a rotation.
_PAD_VALUE = 255


def pixel_size_mm(dpi: int) -> float:
    """Physical edge length of one pixel in millimetres."""
    return 25.4 / float(dpi)


def uniform_scale(original_shape: tuple, target_size: tuple) -> float:
    """The single scale factor that fits the image inside the target grid."""
    height, width = original_shape[:2]
    target_width, target_height = target_size
    return min(target_width / float(width), target_height / float(height))


def calibrated_pixel_size_mm(original_shape: tuple,
                             cfg: CalibrationConfig) -> float:
    """Physical size of one pixel after scaling onto the common grid.

    Resizing changes how much of the finger each pixel covers, so the physical
    scale is updated alongside the resize; that is what keeps pixel dimensions
    and physical measurements consistent.
    """
    return pixel_size_mm(cfg.sensor_dpi) / uniform_scale(original_shape,
                                                         cfg.target_size)


def scale(image: np.ndarray, cfg: CalibrationConfig) -> tuple:
    """Scale uniformly onto the common grid, padding the shorter side.

    Returns the calibrated image and the (x, y) offset at which the scaled
    content was placed, so that a coordinate on the grid can be mapped back
    to the original capture.
    """
    height, width = image.shape[:2]
    target_width, target_height = cfg.target_size
    factor = uniform_scale(image.shape, cfg.target_size)

    new_width = max(int(round(width * factor)), 1)
    new_height = max(int(round(height * factor)), 1)
    interpolation = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_width, new_height),
                         interpolation=interpolation)

    offset_x = (target_width - new_width) // 2
    offset_y = (target_height - new_height) // 2
    canvas = np.full((target_height, target_width), _PAD_VALUE,
                     dtype=image.dtype)
    canvas[offset_y:offset_y + new_height,
           offset_x:offset_x + new_width] = resized
    return canvas, (offset_x, offset_y), (new_width, new_height)


def content_mask(shape: tuple, offset: tuple, size: tuple) -> np.ndarray:
    """255 where the calibrated frame holds capture, 0 in the padding.

    The padding this marks is bright, not dark, so ``m1.padding_mask`` cannot
    find it: that function looks for a dead sensor margin near grey level 0.
    Nothing downstream could distinguish the padded border from a genuinely
    white background without being told, and the consequence of not telling it
    was measurable. The padding is a third to a half of the frame on every
    database whose capture is not already 640 by 480 - DB2 30 per cent, DB4 45,
    DB3 55 - and those blocks were taking part in the segmentation statistics
    and in its Otsu threshold, dragging the split away from print against
    background and towards padding against everything else. On DB3 the
    threshold moved from 89 to 157 once the padding was excluded, and the
    share of the capture admitted as print fell from 91.9 to 57.8 per cent.
    """
    offset_x, offset_y = offset
    width, height = size
    mask = np.zeros(shape[:2], np.uint8)
    mask[offset_y:offset_y + height, offset_x:offset_x + width] = 255
    return mask


def calibrate(image: np.ndarray, cfg: CalibrationConfig) -> dict:
    """Full calibration: uniform scaling onto the common grid.

    Returns the calibrated image together with the metadata the later stages
    and the dashboard need in order to report measurements in physical units.
    """
    original_shape = image.shape
    calibrated, offset, size = scale(image, cfg)
    return {
        "image": calibrated,
        "pixel_size_mm": calibrated_pixel_size_mm(original_shape, cfg),
        "scale": uniform_scale(original_shape, cfg.target_size),
        "offset": offset,
        "content_size": size,
        "content": content_mask(calibrated.shape, offset, size),
        "original_shape": original_shape,
    }
