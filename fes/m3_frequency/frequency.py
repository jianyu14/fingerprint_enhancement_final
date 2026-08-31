# Module 3 (Member 3) - Ridge Frequency Image (x-signature)
"""Stage 3: estimate the local ridge frequency, block by block.

The Gabor filter of stage 4 must be tuned to the true local ridge spacing. If
the tuning wavelength is too large the filter merges adjacent ridges into one
thick ridge and fine detail is lost; too small and it splits a single ridge in
two. Ridge spacing is not constant across a print - it is wider on the
periphery than around the core - so a single global value cannot be correct
everywhere. This module therefore produces a frequency *image*, one value per
block, exactly as the reference method requires.

Method (Hong, Wan & Jain 1998, section 2.5)
-------------------------------------------
1. Divide the normalised image into blocks of w x w (w = 16).
2. For each block, take an oriented window of l x w (32 x 16) defined in the
   ridge coordinate system: the long axis lies across the ridges, the short
   axis along them.
3. Average the window along the ridge direction to obtain the x-signature
   X[0..l-1] (eq. 13-15). Where no minutia or singular point falls inside the
   window this is a discrete sinusoid with the same frequency as the ridges.
4. Let T be the average number of pixels between consecutive peaks; the ridge
   frequency is 1/T. If fewer than two peaks are found, mark the block invalid
   with the value -1.
5. At a fixed 500 dpi capture resolution the ridge frequency must lie within
   [1/25, 1/3]; an estimate outside that range is also marked invalid.
6. Interpolate the invalid blocks from their valid neighbours using the
   Gaussian-weighted rule of eq. 16, iterating until none remain.
7. Low-pass filter the frequency image with a 7 x 7 filter (eq. 17), because
   inter-ridge distance changes only slowly across a print.

This module also returns the three x-signature shape features used by the
region-mask classifier of stage 4 - amplitude, frequency and variance
(section 2.6) - since they fall out of the same computation.

Reference:
    L. Hong, Y. Wan and A. Jain, "Fingerprint image enhancement: Algorithm and
    performance evaluation", IEEE TPAMI, 20(8), 1998, pp. 777-789.
"""

import cv2
import numpy as np
from scipy import ndimage

BLOCK = 16          # w, block size
WINDOW = 32         # l, length of the oriented window across the ridges

# Valid ridge frequency range for a 500 dpi capture (paper, section 2.5 step 4),
# expressed here as the equivalent wavelength in pixels.
MIN_WAVELENGTH = 3.0
MAX_WAVELENGTH = 25.0

_INVALID = -1.0
_INTERP_KERNEL = 7          # wW, size of the interpolation kernel
_INTERP_SIGMA = 3.0         # variance of nine, per the paper
_LOWPASS_KERNEL = 7         # wl, size of the final low-pass filter
_MAX_INTERP_PASSES = 30     # safety bound on the iteration of eq. 16


def _oriented_windows(normalised, orientation_blocks, block, window):
    """Sample the l x w oriented window of every block in one pass.

    Building the sample coordinates for all blocks at once and interpolating
    them with a single call is far quicker than rotating the whole image once
    per block, which is what the previous implementation did.

    Returns an array of shape (blocks_y, blocks_x, window, block).
    """
    blocks_y, blocks_x = orientation_blocks.shape

    # Block centres on the pixel grid.
    centre_y = (np.arange(blocks_y) * block + block / 2.0)[:, None]
    centre_x = (np.arange(blocks_x) * block + block / 2.0)[None, :]

    # Unit vector along the ridges, and its normal. The window is swept along
    # the normal (index k) and averaged along the ridge (index d).
    along_x = np.cos(orientation_blocks)
    along_y = np.sin(orientation_blocks)
    normal_x, normal_y = along_y, -along_x

    k = (np.arange(window) - window / 2.0)[None, None, :, None]
    d = (np.arange(block) - block / 2.0)[None, None, None, :]

    xs = (centre_x[..., None, None] + k * normal_x[..., None, None]
          + d * along_x[..., None, None])
    ys = (centre_y[..., None, None] + k * normal_y[..., None, None]
          + d * along_y[..., None, None])

    samples = ndimage.map_coordinates(
        normalised.astype(np.float32), [ys.ravel(), xs.ravel()],
        order=1, mode="nearest")
    return samples.reshape(blocks_y, blocks_x, window, block)


def _signature_features(signature):
    """Wavelength and shape features of one x-signature.

    Returns (wavelength, amplitude, variance). The wavelength is -1 when no
    two consecutive peaks can be found, which is the paper's marker for a
    block whose ridge structure is not a well-formed sinusoid.
    """
    variance = float(signature.var())

    # A three-tap moving average suppresses residual noise without shifting
    # peak positions, so the measured spacing is unaffected.
    smoothed = np.convolve(signature, np.ones(3) / 3.0, mode="same")
    centred = smoothed - smoothed.mean()

    peaks = [i for i in range(1, len(centred) - 1)
             if centred[i] > centred[i - 1] and centred[i] >= centred[i + 1]
             and centred[i] > 0]
    if len(peaks) < 2:
        return _INVALID, 0.0, variance

    spacing = float(np.mean(np.diff(peaks)))

    # Amplitude: mean peak height less mean depth of the valleys lying between
    # consecutive peaks (paper, section 2.6, feature alpha).
    valleys = [int(np.argmin(centred[peaks[i]:peaks[i + 1]])) + peaks[i]
               for i in range(len(peaks) - 1)]
    amplitude = float(np.mean(smoothed[peaks]) - np.mean(smoothed[valleys]))

    if spacing < MIN_WAVELENGTH or spacing > MAX_WAVELENGTH:
        return _INVALID, amplitude, variance
    return spacing, amplitude, variance


def _interpolate_invalid(wavelength):
    """Fill blocks marked invalid from their valid neighbours (eq. 16).

    The estimate at an invalid block is the Gaussian-weighted mean of the
    valid blocks around it. Because a block may have no valid neighbour on the
    first pass, the rule is iterated until every block carries a value, which
    is what lets a frequency estimate reach into a locally corrupted patch.
    """
    kernel_1d = cv2.getGaussianKernel(_INTERP_KERNEL, _INTERP_SIGMA)
    kernel = (kernel_1d @ kernel_1d.T).astype(np.float32)

    out = wavelength.astype(np.float32).copy()
    for _ in range(_MAX_INTERP_PASSES):
        invalid = out <= 0
        if not invalid.any():
            break
        valid_values = np.where(invalid, 0.0, out)       # mu(x) in the paper
        valid_flags = (~invalid).astype(np.float32)      # delta(x) in the paper
        weighted = cv2.filter2D(valid_values, -1, kernel,
                                borderType=cv2.BORDER_REFLECT)
        support = cv2.filter2D(valid_flags, -1, kernel,
                               borderType=cv2.BORDER_REFLECT)
        filled = np.divide(weighted, support,
                           out=np.zeros_like(weighted), where=support > 1e-6)
        progress = invalid & (support > 1e-6)
        if not progress.any():
            break                       # no valid block anywhere within reach
        out = np.where(progress, filled, out)
    if (out <= 0).any():
        # Degenerate image with no usable block at all: fall back to the
        # midpoint of the physically valid range rather than failing.
        fallback = out[out > 0].mean() if (out > 0).any() else 8.0
        out = np.where(out <= 0, fallback, out)
    return out


def estimate(normalised, orientation_blocks, block=BLOCK, window=WINDOW):
    """Compute the ridge frequency image and the x-signature shape features.

    Returns a dictionary:
        wavelength_blocks  interpolated, smoothed ridge wavelength per block
        raw_wavelength     the measurement before interpolation (-1 = invalid)
        amplitude          feature alpha of the x-signature, per block
        variance           feature gamma of the x-signature, per block
        valid              True where the wavelength was measured directly
        median_wavelength  median over the directly measured blocks
    """
    windows = _oriented_windows(normalised, orientation_blocks, block, window)
    signatures = windows.mean(axis=3)          # average along the ridge, eq. 13

    blocks_y, blocks_x = orientation_blocks.shape
    raw = np.full((blocks_y, blocks_x), _INVALID, np.float32)
    amplitude = np.zeros((blocks_y, blocks_x), np.float32)
    variance = np.zeros((blocks_y, blocks_x), np.float32)
    for by in range(blocks_y):
        for bx in range(blocks_x):
            wl, amp, var = _signature_features(signatures[by, bx])
            raw[by, bx] = wl
            amplitude[by, bx] = amp
            variance[by, bx] = var

    valid = raw > 0
    filled = _interpolate_invalid(raw)
    smoothed = cv2.GaussianBlur(filled, (_LOWPASS_KERNEL, _LOWPASS_KERNEL), 0)
    smoothed = np.clip(smoothed, MIN_WAVELENGTH, MAX_WAVELENGTH)

    median = float(np.median(raw[valid])) if valid.any() else 8.0
    return {
        "wavelength_blocks": smoothed,
        "raw_wavelength": raw,
        "amplitude": amplitude,
        "variance": variance,
        "valid": valid,
        "median_wavelength": median,
    }


def to_pixels(wavelength_blocks, shape):
    """Resample the block wavelength image onto the pixel grid."""
    height, width = shape
    return cv2.resize(wavelength_blocks, (width, height),
                      interpolation=cv2.INTER_LINEAR)


def visualise(wavelength_blocks, shape):
    """False-colour rendering of the frequency image, for the interface."""
    pixels = to_pixels(wavelength_blocks, shape)
    scaled = cv2.normalize(pixels, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.applyColorMap(scaled.astype(np.uint8), cv2.COLORMAP_VIRIDIS)


def run(normalised, orientation_blocks, cfg=None):
    """Pipeline entry point."""
    block = getattr(cfg, "block", BLOCK) if cfg else BLOCK
    return estimate(normalised, orientation_blocks, block)
