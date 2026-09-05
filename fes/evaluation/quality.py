# Evaluation - no-reference fingerprint image quality metrics.
"""Measures fingerprint image quality without needing a clean reference.

The FVC databases are real captures, so no undegraded counterpart of any image
exists. Full-reference measures such as PSNR, SSIM and MSE cannot be computed
and are not implemented anywhere in this system. Quality is instead judged by
measures that read the image on its own terms, asking whether it carries the
structure a fingerprint should have: a locally consistent ridge direction, a
strong response to a filter tuned to that direction, and a clear alternation
of ridge and valley.

Each metric is computed on the SAME image twice - once as captured and once
after enhancement - so the effect of the pipeline is the change between them.
All four are block-wise and are averaged over the segmented foreground only,
because background contributes no ridge structure and would otherwise dilute
the result differently for different prints.

Metrics, with their direction:

    Orientation Certainty Level (OCL)   higher is better   Lim, Jiang & Yau (2002)
    Orientation coherence               higher is better   Bazen & Gerez (2002)
    Gabor-response quality              higher is better   Shen, Kot & Koo (2001)
    Valid ridge-area percentage         higher is better   ridge-valley clarity

References:
    Lim, E., Jiang, X., & Yau, W. (2002). Fingerprint quality and validity
        analysis. IEEE International Conference on Image Processing.
    Bazen, A. M., & Gerez, S. H. (2002). Systematic methods for the
        computation of the directional fields and singular points of
        fingerprints. IEEE TPAMI, 24(7), 905-919.
    Shen, L., Kot, A., & Koo, W. (2001). Quality measures of fingerprint
        images. Audio- and Video-Based Biometric Person Authentication.
"""

import cv2
import numpy as np

BLOCK = 16          # block side in pixels, matching the pipeline's own grid

# Direction of improvement for every metric this module reports. The runners
# print this alongside each value so a reader never has to guess which way is
# better.
DIRECTION = {
    "ocl": "higher is better",
    "coherence": "higher is better",
    "gabor_quality": "higher is better",
    "valid_ridge_area_pct": "higher is better",
}

METRICS = tuple(DIRECTION)

# Gabor bank for the Shen measure: eight orientations at a fixed wavelength
# near the typical ridge period of a 500 dpi capture.
_SHEN_ORIENTATIONS = 8
_SHEN_WAVELENGTH = 8.0
_SHEN_SIGMA = 4.0
_SHEN_KERNEL = 15
# A block counts as a valid ridge block when its Gabor response spread clears
# this threshold, following the same idea as Shen's foreground/background
# separation. The value is the 25th percentile of the spread measured over
# 2,967 foreground blocks of twelve captured FVC2004 DB1 set B images, so the
# weakest quarter of blocks in a typical capture fall below it and the measure
# has room to move in both directions. Re-derive it for another database with
# calibrate_valid_threshold(); an absolute value is used rather than a
# per-image one so that the before and after figures remain comparable.
_VALID_BLOCK_THRESHOLD = 250.0


def _blocks(shape, block):
    """Top-left corners of every whole block in an image of this shape."""
    height, width = shape
    return [(y, x)
            for y in range(0, height - block + 1, block)
            for x in range(0, width - block + 1, block)]


def _foreground_blocks(mask, block):
    """Which blocks lie mostly inside the segmented print."""
    keep = set()
    for y, x in _blocks(mask.shape, block):
        if mask[y:y + block, x:x + block].mean() > 127:
            keep.add((y, x))
    return keep


# ------------------------------------------------------- individual metrics ---

def orientation_certainty(image, mask=None, block=BLOCK):
    """Orientation Certainty Level, after Lim, Jiang and Yau (2002).

    For each block, the covariance matrix of the intensity gradients is
    formed and its eigenvalues taken. Where the block contains a clear
    unidirectional ridge flow the energy concentrates along one eigenvector,
    so the smaller eigenvalue is close to zero and

        OCL = 1 - lambda_min / lambda_max

    approaches one. Where the block is noise or blank, the two eigenvalues
    are similar and OCL approaches zero.
    """
    grey = image.astype(np.float32)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)

    wanted = (_foreground_blocks(mask, block) if mask is not None
              else set(_blocks(grey.shape, block)))
    values = []
    for y, x in _blocks(grey.shape, block):
        if (y, x) not in wanted:
            continue
        bx = gx[y:y + block, x:x + block].ravel()
        by = gy[y:y + block, x:x + block].ravel()
        a = float(np.mean(bx * bx))
        b = float(np.mean(by * by))
        c = float(np.mean(bx * by))
        trace = a + b
        if trace < 1e-6:
            continue                       # flat block, no gradient at all
        # Closed-form eigenvalues of the 2x2 symmetric covariance matrix.
        spread = np.sqrt(max((a - b) ** 2 + 4.0 * c * c, 0.0))
        lambda_max = 0.5 * (trace + spread)
        lambda_min = 0.5 * (trace - spread)
        if lambda_max < 1e-9:
            continue
        values.append(1.0 - max(lambda_min, 0.0) / lambda_max)
    return float(np.mean(values)) if values else float("nan")


def orientation_coherence(image, mask=None, block=BLOCK):
    """Gradient-coherence quality, after Bazen and Gerez (2002).

        coh = sqrt((Gxx - Gyy)^2 + 4 Gxy^2) / (Gxx + Gyy)

    summed over the block. The value lies in [0, 1] and reports how far the
    gradients within a block agree on a single direction. It is closely
    related to the certainty level above but is normalised differently, so
    the two are reported separately rather than one standing for both.
    """
    grey = image.astype(np.float32)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)

    gxx = cv2.boxFilter(gx * gx, -1, (block, block))
    gyy = cv2.boxFilter(gy * gy, -1, (block, block))
    gxy = cv2.boxFilter(gx * gy, -1, (block, block))

    numerator = np.sqrt((gxx - gyy) ** 2 + 4.0 * gxy ** 2)
    denominator = gxx + gyy
    coherence = np.divide(numerator, denominator,
                          out=np.zeros_like(numerator),
                          where=denominator > 1e-6)
    coherence = np.clip(coherence, 0.0, 1.0)

    if mask is not None:
        inside = mask > 127
        if not inside.any():
            return float("nan")
        return float(coherence[inside].mean())
    return float(coherence.mean())


def _shen_bank(wavelength=_SHEN_WAVELENGTH, sigma=_SHEN_SIGMA,
               size=_SHEN_KERNEL, orientations=_SHEN_ORIENTATIONS):
    """Even-symmetric Gabor kernels at evenly spaced orientations."""
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    kernels = []
    for index in range(orientations):
        phi = index * np.pi / orientations
        x_phi = x * np.cos(phi) + y * np.sin(phi)
        y_phi = -x * np.sin(phi) + y * np.cos(phi)
        envelope = np.exp(-0.5 * (x_phi ** 2 + y_phi ** 2) / sigma ** 2)
        kernel = envelope * np.cos(2.0 * np.pi * x_phi / wavelength)
        kernels.append(kernel - kernel.mean())
    return kernels


def gabor_quality(image, mask=None, block=BLOCK, return_blocks=False):
    """Gabor-response quality, after Shen, Kot and Koo (2001).

    A bank of Gabor filters at several orientations is applied, and for each
    block the standard deviation of the mean responses across orientations is
    taken. A block containing well-formed parallel ridges responds strongly to
    the filter aligned with them and weakly to the others, so the spread is
    large. A blurred or noisy block responds similarly to all of them, so the
    spread is small.
    """
    grey = image.astype(np.float32)
    responses = [np.abs(cv2.filter2D(grey, cv2.CV_32F, kernel,
                                     borderType=cv2.BORDER_REPLICATE))
                 for kernel in _shen_bank()]

    wanted = (_foreground_blocks(mask, block) if mask is not None
              else set(_blocks(grey.shape, block)))
    values, per_block = [], {}
    for y, x in _blocks(grey.shape, block):
        if (y, x) not in wanted:
            continue
        means = [float(r[y:y + block, x:x + block].mean()) for r in responses]
        spread = float(np.std(means))
        per_block[(y, x)] = spread
        values.append(spread)

    mean = float(np.mean(values)) if values else float("nan")
    return (mean, per_block) if return_blocks else mean


def valid_ridge_area(image, mask=None, block=BLOCK,
                     threshold=_VALID_BLOCK_THRESHOLD):
    """Percentage of the foreground carrying a clear ridge-valley structure.

    Ridge-valley clarity is judged by the same Gabor spread used above: a
    block whose response varies strongly with orientation contains a
    resolvable ridge and valley, and one whose response is flat does not. The
    measure is the share of foreground blocks that clear the threshold, so it
    reports how much of the print is actually usable rather than how good the
    best part of it is.
    """
    _mean, per_block = gabor_quality(image, mask, block, return_blocks=True)
    if not per_block:
        return float("nan")
    valid = sum(1 for spread in per_block.values() if spread >= threshold)
    return 100.0 * valid / len(per_block)


# --------------------------------------------------------------- reporting ---

def measure(image, mask=None, block=BLOCK):
    """Every no-reference metric for one image, as a dictionary."""
    return {
        "ocl": orientation_certainty(image, mask, block),
        "coherence": orientation_coherence(image, mask, block),
        "gabor_quality": gabor_quality(image, mask, block),
        "valid_ridge_area_pct": valid_ridge_area(image, mask, block),
    }


def before_after(original, enhanced, mask=None, block=BLOCK):
    """Measure the same image before and after enhancement.

    Returns a flat dictionary with a ``_before``, ``_after`` and ``_delta``
    entry per metric, so a row of results can be written straight to CSV. The
    same foreground mask is used for both, so the comparison is over identical
    territory rather than over whatever each version happens to segment.
    """
    before = measure(original, mask, block)
    after = measure(enhanced, mask, block)
    row = {}
    for name in METRICS:
        row[f"{name}_before"] = before[name]
        row[f"{name}_after"] = after[name]
        row[f"{name}_delta"] = after[name] - before[name]
    return row


def calibrate_valid_threshold(images, masks, percentile=25.0, block=BLOCK):
    """Re-derive the valid-block threshold from a set of captured images.

    The threshold marks where ridge-valley structure stops being resolvable,
    and that boundary sits at a different response level for a different
    sensor. Pass the captured images and their foreground masks and this
    returns the requested percentile of the block spread, which is how the
    shipped default was obtained.
    """
    spreads = []
    for image, mask in zip(images, masks):
        _mean, per_block = gabor_quality(image, mask, block,
                                         return_blocks=True)
        spreads.extend(per_block.values())
    if not spreads:
        return float("nan")
    return float(np.percentile(np.asarray(spreads), percentile))


# Names short enough to fit a narrow readings column without being cut off.
# The full names, with their citations, stay in describe() for the report.
SHORT_NAME = {
    "ocl": "Orientation certainty",
    "coherence": "Orientation coherence",
    "gabor_quality": "Gabor response",
    "valid_ridge_area_pct": "Valid ridge area",
}


def describe():
    """Human-readable name and direction of each metric, for output headers."""
    return {
        "ocl": ("Orientation Certainty Level (Lim, Jiang & Yau 2002)",
                DIRECTION["ocl"]),
        "coherence": ("Orientation coherence (Bazen & Gerez 2002)",
                      DIRECTION["coherence"]),
        "gabor_quality": ("Gabor-response quality (Shen, Kot & Koo 2001)",
                          DIRECTION["gabor_quality"]),
        "valid_ridge_area_pct": ("Valid ridge area, per cent of foreground",
                                 DIRECTION["valid_ridge_area_pct"]),
    }
