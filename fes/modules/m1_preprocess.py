# Module 1 (Member 1) - Preprocessing, Noise Removal and Normalisation
# Shared Core Requirement: Preprocessing (noise removal + image enhancement).
"""Stage 1 of the fingerprint enhancement pipeline.

Cleans the raw input and standardises its intensity so that the later stages
(orientation, frequency, region mask, Gabor) operate on a consistent signal.

Design rationale
----------------
The degradation present in this dataset was measured before this module was
written, rather than assumed:

    Simple  additive Gaussian noise, sigma ~11 grey levels, plus light
            salt-and-pepper; no geometric change.
    Medium  the same noise plus a 5 degree rotation, which leaves black
            padding wedges in the image corners.
    Hard    dense pepper noise pinned at grey level 0 (~11 per cent of
            pixels) plus a 10 degree rotation.

Two consequences drive the design:

1.  A blanket median filter is the wrong tool. The measured ridge wavelength
    is 7-9 px, so a ridge is roughly 4 px wide; a 5x5 median (let alone two
    passes of one) attacks structure at exactly ridge scale and is a major
    cause of lost ridge detail. Instead a *switching* median is used:
    corrupted pixels are detected first and only those pixels are replaced,
    so genuine ridge texture is left untouched.

2.  The black rotation padding must be identified and excluded. It is a step
    edge of roughly 200 grey levels; if it reaches the Gabor stage the filter
    rings along it and produces a false straight "ridge" down the border.

Steps:
    1. padding detection      - locate the black rotation wedges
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

# Impulse noise in this dataset sits at the extremes of the grey range.
_DARK_IMPULSE = 8         # pepper level (measured: exactly 0 on Hard images)
_BRIGHT_IMPULSE = 247     # salt level
# A pixel is also treated as impulse if it deviates from its local median by
# more than this, which catches impulses that are not fully saturated.
_MEDIAN_DEVIATION = 45

# Hong-Wan-Jain normalisation targets (paper section 2.3, Fig. 6).
_TARGET_MEAN = 100.0
_TARGET_VAR = 100.0


def padding_mask(image, level=_DARK_IMPULSE, min_area_frac=0.001):
    """Locate the black padding introduced by rotating the image.

    The padding is distinguishable from pepper noise by its geometry rather
    than its intensity: both sit at grey level 0, but the padding forms large
    regions that touch the image border, whereas pepper noise forms many tiny
    isolated blobs. Connected-component analysis separates the two.

    Returns a uint8 mask in which 255 marks padding.
    """
    h, w = image.shape
    dark = (image <= level).astype(np.uint8)
    # Pepper noise sits at the same grey level as the wedge, so it must be
    # removed before the components are labelled. On a Hard image the pepper is
    # dense enough that closing first would bridge the dots into one giant
    # component spanning the print. Opening removes the dots, because they are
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
    # Grow slightly, because the interpolation ramp at the wedge edge is not
    # fully black and must be excluded too.
    return cv2.dilate(
        pad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def impulse_mask(image, padding=None):
    """Flag pixels corrupted by impulse (salt-and-pepper) noise.

    Two detectors are combined: saturation at either end of the grey range,
    and a large deviation from the local 3x3 median. Padding pixels are
    excluded so the black rotation wedge is not mistaken for noise.
    """
    median = cv2.medianBlur(image, 3)
    deviation = np.abs(image.astype(np.int16) - median.astype(np.int16))
    flagged = ((image <= _DARK_IMPULSE) | (image >= _BRIGHT_IMPULSE) |
               (deviation > _MEDIAN_DEVIATION))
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

    The standard deviation of a block containing ridges is dominated by the
    ridges themselves, so a global estimate would be meaningless. A low
    percentile of the block standard deviations samples the smooth background
    instead, where the remaining spread is the noise.
    """
    img = image.astype(np.float32)
    mean = cv2.boxFilter(img, -1, (block, block))
    mean_square = cv2.boxFilter(img * img, -1, (block, block))
    std = np.sqrt(np.maximum(mean_square - mean * mean, 0.0))
    if valid is not None:
        std = std[valid > 0]
    if std.size == 0:
        return 0.0
    return float(np.percentile(std, 10))


def nlm_denoise(image, sigma):
    """Non-local means with a strength derived from the measured noise.

    A fixed strength would either under-clean the noisy levels or smear ridge
    detail on the clean ones, so the filter parameter tracks the estimated
    noise standard deviation.
    """
    strength = float(np.clip(sigma, 3.0, 12.0))
    return cv2.fastNlMeansDenoising(image, None, h=strength,
                                    templateWindowSize=7, searchWindowSize=21)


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


def run(image, denoise_strength=None):
    """Full preprocessing.

    ``denoise_strength`` overrides the automatic non-local means strength;
    None estimates it from the measured noise, which is the default.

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
    valid = np.where(padding > 0, 0, 255).astype(np.uint8)

    impulse_pct = 100.0 * float(impulse_mask(image, padding).mean())

    work = _fill_padding(image, padding, valid)
    work = switching_median(work, padding)
    sigma = estimate_noise_sigma(work, valid)
    work = nlm_denoise(work, sigma if denoise_strength is None
                       else denoise_strength)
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
    smoothed = nlm_denoise(switched, estimate_noise_sigma(switched, valid))
    stretched = contrast_stretch(smoothed, valid)
    normalised = normalise(stretched, valid)
    return {
        "Switching median": switched,
        "Non-local means": smoothed,
        "Stretched": stretched,
        "Normalised": cv2.normalize(normalised, None, 0, 255,
                                    cv2.NORM_MINMAX).astype(np.uint8),
    }
