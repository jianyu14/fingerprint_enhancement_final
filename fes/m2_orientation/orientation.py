# Module 2 (Member 2) - Ridge Orientation Field Estimation
"""Stage 2: estimate the ridge orientation field.

The orientation field records the direction in which ridges flow. It is the
input that lets the Gabor filter of stage 4 smooth ALONG ridges and sharpen
ACROSS them, and it also supplies the ridge coordinate system in which stage 3
measures ridge frequency.

Method (Hong, Wan & Jain 1998, section 2.4)
-------------------------------------------
1. Divide the normalised image into blocks of w x w (w = 16).
2. Compute the pixel gradients with a Sobel operator.
3. Accumulate the least-mean-square block estimate

       Vx(i,j) = sum 2 * gx * gy          (eq. 5)
       Vy(i,j) = sum (gx^2 - gy^2)        (eq. 6)
       theta   = 0.5 * atan2(Vx, Vy)      (eq. 7)

4. Convert to the continuous doubled-angle vector field (eq. 8, 9) and
   low-pass filter it with a wF x wF filter, wF = 5 (eq. 10, 11). Doubling the
   angle is required because orientation is defined modulo pi: averaging the
   raw angles would cancel 0 degrees against 179 degrees.
5. Recover the smoothed orientation (eq. 12).

Why smoothing at BLOCK level matters
------------------------------------
The previous implementation smoothed the doubled-angle field at pixel level
with a Gaussian of sigma = 18 px, which is about 2.5 ridge periods. That
suppresses noise, but it also flattens the genuine high-curvature flow around
cores and deltas, so the enhanced ridges stop following the true pattern
exactly where the pattern is most distinctive. Following the paper, the field
is estimated per 16 x 16 block and smoothed with a small 5 x 5 filter on the
block grid: equally robust to noise, but curvature is preserved because the
smoothing support is a handful of blocks rather than a wide pixel kernel.

Reference:
    L. Hong, Y. Wan and A. Jain, "Fingerprint image enhancement: Algorithm and
    performance evaluation", IEEE TPAMI, 20(8), 1998, pp. 777-789.
"""

import cv2
import numpy as np

BLOCK = 16          # w, the block size of the orientation image
_FILTER = 5         # wF, the size of the block-level low-pass filter


def _block_means(field, blocks_y, blocks_x):
    """Average a pixel-level field over the block grid.

    Area interpolation to the block-grid size is exactly a block mean when the
    image dimensions are multiples of the block size, which the caller ensures
    by padding, and it is far quicker than an explicit loop.
    """
    return cv2.resize(field, (blocks_x, blocks_y), interpolation=cv2.INTER_AREA)


def _pad_to_blocks(image, block):
    """Pad the image up to a whole number of blocks by edge replication."""
    height, width = image.shape
    pad_y = (-height) % block
    pad_x = (-width) % block
    if pad_y or pad_x:
        image = cv2.copyMakeBorder(image, 0, pad_y, 0, pad_x,
                                   cv2.BORDER_REPLICATE)
    return image, height, width


def estimate_blocks(normalised, block=BLOCK, filter_size=_FILTER):
    """Return the smoothed block orientation field and its coherence.

    orientation  (blocks_y, blocks_x) float array of ridge directions in
                 radians, measured anticlockwise from the x axis, in [0, pi)
    coherence    (blocks_y, blocks_x) float array in [0, 1] measuring how
                 consistently the gradients inside the block agree on one
                 direction. Low coherence marks noise, scars and background.
    """
    padded, height, width = _pad_to_blocks(normalised.astype(np.float32), block)
    blocks_y = padded.shape[0] // block
    blocks_x = padded.shape[1] // block

    gx = cv2.Sobel(padded, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(padded, cv2.CV_32F, 0, 1, ksize=3)

    # Least-mean-square block estimate, eq. 5 and 6. Block means are used
    # instead of block sums; the constant factor cancels inside the arctangent.
    vx = _block_means(2.0 * gx * gy, blocks_y, blocks_x)
    vy = _block_means(gx * gx - gy * gy, blocks_y, blocks_x)
    energy = _block_means(gx * gx + gy * gy, blocks_y, blocks_x)

    # Doubled-angle vector field, eq. 8 and 9, then the low-pass filter of
    # eq. 10 and 11 applied on the block grid.
    magnitude = np.sqrt(vx * vx + vy * vy) + 1e-9
    phi_x = cv2.GaussianBlur(vx / magnitude, (filter_size, filter_size), 0)
    phi_y = cv2.GaussianBlur(vy / magnitude, (filter_size, filter_size), 0)

    # eq. 12. The gradient direction is orthogonal to the ridge direction, so
    # a quarter turn converts one into the other.
    orientation = 0.5 * np.arctan2(phi_x, phi_y) + np.pi / 2.0

    coherence = cv2.GaussianBlur(magnitude / (energy + 1e-9),
                                 (filter_size, filter_size), 0)
    return orientation % np.pi, np.clip(coherence, 0.0, 1.0)


def to_pixels(block_field, shape, doubled_angle=False):
    """Resample a block-level field back onto the pixel grid.

    An orientation field must be interpolated in the doubled-angle domain, for
    the same reason it must be smoothed there: interpolating raw angles across
    the 0/pi wrap-around would invent directions that are not present in
    either neighbour.
    """
    height, width = shape
    if doubled_angle:
        cos2 = cv2.resize(np.cos(2 * block_field), (width, height),
                          interpolation=cv2.INTER_LINEAR)
        sin2 = cv2.resize(np.sin(2 * block_field), (width, height),
                          interpolation=cv2.INTER_LINEAR)
        return (0.5 * np.arctan2(sin2, cos2)) % np.pi
    return cv2.resize(block_field, (width, height),
                      interpolation=cv2.INTER_LINEAR)


def estimate(normalised, block=BLOCK, filter_size=_FILTER):
    """Per-pixel ridge orientation in radians, for convenience and testing."""
    orientation, _ = estimate_blocks(normalised, block, filter_size)
    return to_pixels(orientation, normalised.shape, doubled_angle=True)


def coherence(normalised, block=BLOCK, filter_size=_FILTER):
    """Per-pixel orientation coherence in [0, 1]."""
    _, coherence_blocks = estimate_blocks(normalised, block, filter_size)
    return to_pixels(coherence_blocks, normalised.shape)


def normalise_unit(image):
    """Zero mean, unit standard deviation. Retained for callers that need it."""
    img = image.astype(np.float32)
    return (img - img.mean()) / (img.std() + 1e-6)


def visualise(orientation):
    """Greyscale rendering of the orientation field, for the interface."""
    return cv2.normalize(np.cos(2 * orientation), None, 0, 255,
                         cv2.NORM_MINMAX).astype(np.uint8)


def line_overlay(image, orientation, step=BLOCK, mask=None):
    """Draw the orientation field as a line field over the image."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    half = step // 2
    for y in range(half, image.shape[0] - half, step):
        for x in range(half, image.shape[1] - half, step):
            if mask is not None and mask[y, x] == 0:
                continue
            angle = orientation[y, x]
            dx = int(round(half * np.cos(angle)))
            dy = int(round(half * np.sin(angle)))
            cv2.line(canvas, (x - dx, y - dy), (x + dx, y + dy),
                     (0, 90, 255), 1, cv2.LINE_AA)
    return canvas


def run(normalised, cfg=None):
    """Pipeline entry point: block orientation, block coherence, pixel field."""
    block = getattr(cfg, "block", BLOCK) if cfg else BLOCK
    orientation, coherence_blocks = estimate_blocks(normalised, block)
    return {
        "orientation_blocks": orientation,
        "coherence_blocks": coherence_blocks,
        "orientation": to_pixels(orientation, normalised.shape,
                                 doubled_angle=True),
        "coherence": to_pixels(coherence_blocks, normalised.shape),
        "block": block,
    }
