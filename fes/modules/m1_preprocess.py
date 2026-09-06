# Module 1 (Member 1) - Preprocessing, Noise Removal and Normalisation
# Shared Core Requirement: Preprocessing (noise removal + image enhancement).
"""Stage 1 of the fingerprint enhancement pipeline.

Cleans the raw input and standardises its intensity so that the later stages
(orientation, frequency, region mask, Gabor) operate on a consistent signal.

Design rationale
----------------
The FVC databases are live-scan captures, so their degradation is whatever the
sensor and the finger produced: sensor noise and speckle, dry or wet contact
giving broken or smeared ridges, uneven pressure, and residue from a previous
impression. Nothing is added synthetically, here or anywhere in the system.

Two consequences drive the design:

1.  A blanket median filter is the wrong tool. At 500 dpi the ridge period is
    roughly 8-10 px, so a ridge is about 4-5 px wide; a 5x5 median attacks
    structure at exactly ridge scale and is a major cause of lost ridge
    detail. Instead a *switching* median is used: corrupted pixels are
    detected first and only those pixels are replaced, so genuine ridge
    texture is left untouched.

2.  Uniform dark or blank borders must be identified and excluded. Some
    captures carry a dead margin where the sensor recorded nothing, and it is
    a step edge of a hundred grey levels or more; if it reaches the Gabor
    stage the filter rings along it and produces a false straight "ridge"
    down the border.

Steps:
    1. border detection       - locate dead sensor margins
    2. switching median       - remove impulse noise, keep ridge detail
    3. non-local means        - remove residual Gaussian noise, strength set
                                from a measured noise estimate
    4. contrast stretch       - expand dynamic range over the valid region
    5. normalisation          - fix mean/variance (Hong, Wan & Jain 1998, eq. 3)

Reference:
    L. Hong, Y. Wan and A. Jain, "Fingerprint image enhancement: Algorithm and
    performance evaluation", IEEE TPAMI, 20(8), 1998, pp. 777-789.
"""

import cv2
import numpy as np

# Impulse detection. A pixel is impulse noise only if it disagrees with its
# own neighbourhood: sitting at the extreme of the grey range is not by itself
# evidence of anything. The FVC captures are mostly saturated white background
# - 91 per cent of a typical DB1 frame is at or above the salt level, and
# 99.6 per cent of those pixels deviate by five grey levels or less from their
# local median - so a saturation-only test flags the whole background as noise
# and, on the high-contrast thermal captures of DB3, flags the dark ridges too.
_DARK_IMPULSE = 8         # pepper level: impulses saturate at black
_BRIGHT_IMPULSE = 247     # salt level
# Deviation from the local median that marks a pixel as corrupted. Saturated
# pixels are held to the lower threshold, since an impulse driven all the way
# to black or white is more likely to be noise than a mid-grey outlier is.
_MEDIAN_DEVIATION = 45
_SATURATED_DEVIATION = 20

# Block standard deviation at or below which a neighbourhood is treated as
# carrying no signal at all, and so nothing to measure noise from.
_FLAT_BLOCK_STD = 0.5

# Bounds applied to the automatic denoising strength only. See
# automatic_strength for what they are and are not.
_MIN_STRENGTH = 3.0
_MAX_STRENGTH = 12.0

# Immerkaer's noise-estimation mask: a difference of two Laplacians, which
# cancels any locally linear intensity ramp and leaves the noise.
_NOISE_MASK = np.array([[1.0, -2.0, 1.0],
                        [-2.0, 4.0, -2.0],
                        [1.0, -2.0, 1.0]], np.float32)

# Hong-Wan-Jain normalisation targets (paper section 2.3, Fig. 6).
_TARGET_MEAN = 100.0
_TARGET_VAR = 100.0


def padding_mask(image, level=_DARK_IMPULSE, min_area_frac=0.001):
    """Locate dead border regions where the sensor recorded nothing.

    Such a margin is distinguishable from speckle by its geometry rather than
    its intensity: both sit near grey level 0, but a dead margin forms a large
    region touching the image border, whereas speckle forms many tiny isolated
    blobs. Connected-component analysis separates the two.

    Returns a uint8 mask in which 255 marks padding.
    """
    h, w = image.shape
    dark = (image <= level).astype(np.uint8)
    # Pepper noise sits at the same grey level as the wedge, so it must be
    # removed before the components are labelled. Where speckle is dense,
    # closing first would bridge the dots into one giant component spanning
    # the print. Opening removes the dots, because they are
    # only a few pixels across, and the solid wedge survives it; closing
    # afterwards then fills the pepper-sized holes inside the wedge itself.
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, element)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, element)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    pad = np.zeros((h, w), np.uint8)
    min_area = min_area_frac * image.size
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue                       # too small: this is pepper noise
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            pad[labels == i] = 255         # touches the border: this is padding
    # Grow slightly, because the ramp at the margin edge is not fully black
    # and must be excluded too.
    return cv2.dilate(
        pad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def impulse_mask(image, padding=None):
    """Flag pixels corrupted by impulse (salt-and-pepper) noise.

    Every detection requires disagreement with the local 3x3 median, because
    a pixel that matches its neighbours is not corrupted however bright or
    dark it is. Saturation at either end of the grey range lowers the
    threshold rather than triggering the detection on its own. Padding pixels
    are excluded so a dead sensor margin is not mistaken for noise.
    """
    median = cv2.medianBlur(image, 3)
    deviation = np.abs(image.astype(np.int16) - median.astype(np.int16))
    saturated = (image <= _DARK_IMPULSE) | (image >= _BRIGHT_IMPULSE)
    flagged = ((deviation > _MEDIAN_DEVIATION) |
               (saturated & (deviation > _SATURATED_DEVIATION)))
    if padding is not None:
        flagged &= (padding == 0)
    return flagged.astype(np.uint8)


def switching_median(image, padding=None, passes=3):
    """Replace only the pixels detected as impulse noise.

    Each pass re-detects the remaining impulses and substitutes the local
    median at those positions alone, widening the aperture if impulses
    survive. Uncorrupted pixels are copied through unchanged, which is what
    preserves the fine ridge detail a blanket median destroys.
    """
    out = image.copy()
    for i in range(passes):
        flagged = impulse_mask(out, padding)
        if not flagged.any():
            break
        aperture = 3 + 2 * i               # 3, 5, 7: widen if impulses remain
        median = cv2.medianBlur(out, aperture)
        out = np.where(flagged > 0, median, out)
    return out


def estimate_noise_sigma(image, valid=None, block=8):
    """Estimate the additive noise level from the flattest blocks.

    Immerkaer's estimator (1996). The image is convolved with a 3x3 mask that
    cancels any locally linear intensity ramp, so ridges and shading pass
    through it almost unchanged and what remains is dominated by the noise.
    The mean absolute response is then scaled to a standard deviation:

        sigma = sqrt(pi / 2) * mean(|I * M|) / 6

    Measuring the block standard deviation instead, as this function did
    previously, does not work on these captures. Most of an FVC frame is
    background written at a single saturated value with a standard deviation
    of exactly zero, so the tenth percentile was zero on every image of all
    four databases and the non-local means strength was silently pinned to its
    lower clamp; excluding the flat blocks then left only blocks containing
    ridges, whose spread is ridge contrast rather than noise.

    Perfectly uniform neighbourhoods are excluded from the average for the
    same reason: they carry no noise to measure and would only dilute it.

    Reference:
        J. Immerkaer, "Fast noise variance estimation", Computer Vision and
        Image Understanding, 64(2), 1996, pp. 300-302.
    """
    img = image.astype(np.float32)
    mean = cv2.boxFilter(img, -1, (block, block))
    mean_square = cv2.boxFilter(img * img, -1, (block, block))
    std = np.sqrt(np.maximum(mean_square - mean * mean, 0.0))

    live = std > _FLAT_BLOCK_STD
    if valid is not None:
        live &= valid > 0
    if not live.any():
        return 0.0

    response = np.abs(cv2.filter2D(img, -1, _NOISE_MASK))
    return float(np.sqrt(np.pi / 2.0) * response[live].mean() / 6.0)


def nlm_denoise(image, strength):
    """Non-local means at the given filter strength.

    The strength is used as given. It is NOT clamped here: this function
    previously clipped its argument to [3, 12], which silently applied to a
    value the user had typed as well as to the automatic estimate, so the
    interface offered a range of 0 to 20 of which only 3 to 12 had any effect
    and a setting of 0 quietly became 3 instead of switching the filter off.
    Clamping belongs to the automatic estimate alone, in ``automatic_strength``.
    """
    if strength <= 0:
        return image.copy()
    return cv2.fastNlMeansDenoising(image, None, h=float(strength),
                                    templateWindowSize=7, searchWindowSize=21)


def automatic_strength(sigma):
    """Filter strength to use when the interface is set to automatic.

    The measured noise is used directly, held within bounds. The bounds are
    guard rails on the estimate rather than derived quantities: the lower one
    keeps a near-zero measurement from disabling the filter on an image that
    does have some noise, and the upper one keeps a single wild measurement
    from erasing ridge structure. Their effect was measured on the twelve
    selected images and is reported in the documentation; the estimate falls
    below the lower bound on the cleanest captures and above the upper bound
    only on the thermal ones.
    """
    return float(np.clip(sigma, _MIN_STRENGTH, _MAX_STRENGTH))


def contrast_stretch(image, valid=None, low_pct=2.0, high_pct=98.0):
    """Percentile contrast stretch computed over the valid region only.

    Percentiles are taken inside the valid region so that the black rotation
    padding, which would otherwise anchor the low percentile at zero, cannot
    compress the useful part of the histogram.
    """
    sample = image[valid > 0] if valid is not None else image
    if sample.size == 0:
        return image.copy()
    low = float(np.percentile(sample, low_pct))
    high = float(np.percentile(sample, high_pct))
    if high <= low:
        return image.copy()
    out = (image.astype(np.float32) - low) * 255.0 / (high - low)
    return np.clip(out, 0, 255).astype(np.uint8)


def normalise(image, valid=None, target_mean=_TARGET_MEAN,
              target_var=_TARGET_VAR):
    """Hong-Wan-Jain normalisation to a prescribed mean and variance (eq. 3).

    This is a pixel-wise operation that does not alter ridge clarity; its
    purpose is to remove variation in grey level along ridges and valleys so
    that the later stages see a consistent signal. Statistics are taken over
    the valid region so the padding cannot bias them.
    """
    img = image.astype(np.float32)
    sample = img[valid > 0] if valid is not None else img
    mean = float(sample.mean())
    variance = float(sample.var())
    if variance < 1e-6:
        return np.full_like(img, target_mean)
    delta = np.sqrt(target_var * ((img - mean) ** 2) / variance)
    return np.where(img > mean, target_mean + delta, target_mean - delta)


def _fill_padding(image, padding, valid):
    """Replace the black wedge with the background level before filtering.

    Left in place, the wedge would be smeared into the print by every
    subsequent filter and would dominate the contrast stretch.
    """
    work = image.copy()
    if padding.any() and (valid > 0).any():
        background = float(np.percentile(image[valid > 0], 90))
        work[padding > 0] = np.uint8(np.clip(background, 0, 255))
    return work


def run(image, denoise_strength=None, content=None):
    """Full preprocessing.

    ``denoise_strength`` overrides the automatic non-local means strength;
    None estimates it from the measured noise, which is the default.

    ``content`` is 255 where the frame holds real capture and 0 in the border
    the calibration added to reach the common grid. That border is bright, so
    ``padding_mask`` cannot find it - it searches for a dead sensor margin near
    grey level 0 - and it has to be supplied by the caller instead. Without it
    the padding was counted as captured data by every measurement taken over
    the valid region: the noise estimate, the contrast stretch percentiles,
    the normalisation statistics and, most damagingly, the segmentation
    threshold in M4.

    Returns a dictionary, so that the later stages can use the validity
    information this stage recovers and not just the cleaned pixels:

        image        denoised, contrast-stretched 8-bit image
        normalised   float image with HWJ mean/variance (input to M2/M3/M4)
        valid        255 where the pixel carries real captured data
        padding      255 where the pixel is black rotation padding
        noise_sigma  estimated noise standard deviation
        impulse_pct  percentage of pixels repaired by the switching median
    """
    padding = padding_mask(image)
    if content is not None:
        padding = np.maximum(padding, np.where(content > 0, 0, 255)
                             .astype(np.uint8))
    valid = np.where(padding > 0, 0, 255).astype(np.uint8)

    impulse_pct = 100.0 * float(impulse_mask(image, padding).mean())

    work = _fill_padding(image, padding, valid)
    work = switching_median(work, padding)
    sigma = estimate_noise_sigma(work, valid)
    work = nlm_denoise(work, automatic_strength(sigma)
                       if denoise_strength is None else denoise_strength)
    work = contrast_stretch(work, valid)

    return {
        "image": work,
        "normalised": normalise(work, valid),
        "valid": valid,
        "padding": padding,
        "noise_sigma": sigma,
        "impulse_pct": impulse_pct,
    }


def stages(image):
    """Intermediate results, for the pipeline-stages view in the interface."""
    padding = padding_mask(image)
    valid = np.where(padding > 0, 0, 255).astype(np.uint8)
    switched = switching_median(_fill_padding(image, padding, valid), padding)
    smoothed = nlm_denoise(
        switched, automatic_strength(estimate_noise_sigma(switched, valid)))
    stretched = contrast_stretch(smoothed, valid)
    normalised = normalise(stretched, valid)
    return {
        "Switching median": switched,
        "Non-local means": smoothed,
        "Stretched": stretched,
        "Normalised": cv2.normalize(normalised, None, 0, 255,
                                    cv2.NORM_MINMAX).astype(np.uint8),
    }
