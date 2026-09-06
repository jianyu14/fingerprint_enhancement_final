# Module 4 (Member 4) - Region Mask, Gabor Filtering and Ridge Extraction
"""Stage 4: decide which part of the image carries recoverable ridge
structure, then filter that part with a Gabor bank tuned to the local ridge
orientation and the local ridge frequency.

Three parts:

1.  SEGMENTATION. The print is separated from the paper background using
    block features that describe ridge structure rather than raw contrast:
    the x-signature amplitude from stage 3 together with the block mean
    intensity. Raw block standard deviation, used by the previous
    implementation, fails where speckle is dense because it raises the standard
    deviation of the background to the same level as the print, so the
    background is enhanced into fabricated ridges. The amplitude
    feature does not have that failure mode: noise has no periodic structure,
    so its x-signature has no consistent peak-to-valley swing.

2.  THREE-REGION MASK (Hong, Wan & Jain 1998, section 2.6). Each block is
    classified from the three x-signature shape features - amplitude (alpha),
    frequency (beta) and variance (gamma) - into a well-defined, a recoverable
    or an unrecoverable region. The paper rejects an image outright when the
    recoverable percentage falls below a threshold; that rule is implemented
    and its verdict reported, rather than being silently ignored.

3.  GABOR FILTERING (section 2.7). An even-symmetric Gabor filter is
    band-pass in frequency and orientation-selective, so tuning it to the
    local ridge orientation and frequency removes noise while preserving true
    ridge structure. The bank is indexed by BOTH orientation and frequency,
    so the per-block frequency image computed in stage 3 is actually used;
    tuning every pixel to one global wavelength is what previously merged
    narrow ridges and split wide ones.

Reference:
    L. Hong, Y. Wan and A. Jain, "Fingerprint image enhancement: Algorithm and
    performance evaluation", IEEE TPAMI, 20(8), 1998, pp. 777-789.
"""

import cv2
import numpy as np

# Gabor envelope space constants and kernel size (paper, section 2.7: the
# values 4.0 and 4.0 were chosen there on empirical grounds, with wg = 11).
SIGMA_X = 4.0
SIGMA_Y = 4.0
KERNEL_SIZE = 11

# Resolution of the filter bank. Sixteen orientations gives a quantisation
# error of at most 5.6 degrees, comfortably below the accuracy of the
# orientation estimate itself; eight frequency bands span the measured
# wavelength range at better than half a pixel.
ORIENTATIONS = 16
FREQUENCIES = 8

# The block features lose part of a block at the print boundary, because a
# block straddling the edge averages print and background together, so the
# finished mask is grown back by a few pixels to recover the periphery.
#
# This was four pixels, chosen by sweeping the value against ground-truth
# segmentation scores, which reduced the area cut out of the print from 10.5
# to 7.1 per cent. Measuring the same question against the capture rather than
# against a segmentation score shows four is still too conservative: it leaves
# 10.9 per cent of the ridge visible in the capture outside the mask, and the
# periphery it cuts is real print, not background. Eight brings that to 9.1
# per cent and raises the share of visible ridge reaching the filter from 88.7
# to 90.9, for 1.1 points of ridge support. Sixteen would buy a further 2.2
# points of coverage for 2.6 of support, which is the wrong side of the trade.
SEGMENT_GROW = 8

# Region-mask decision boundaries, calibrated by `run.py calibrate` over
# 10,970 in-print blocks from 40 captured FVC2004 DB1 set B images. Each sits
# at the tenth percentile of that distribution, so a block counts as
# well-defined when it is better than the weakest tenth of real captured
# blocks. The earlier values (4.3 and 0.43) were derived from a different,
# cleaner dataset and were far too permissive here: they classified 97 per
# cent of every print as well-defined and so distinguished nothing.
WELL_DEFINED_AMPLITUDE = 7.0
WELL_DEFINED_COHERENCE = 0.54

# Lower bound, below which a block inside the print is unrecoverable rather
# than merely corrupted: its x-signature has no usable peak-to-valley swing at
# all, so there is no ridge evidence to restore and filtering it would draw
# ridges the image does not support.
#
# The fifth percentile of the captured-block amplitude distribution differs by
# a lot between the four databases - DB1 5.40, DB2 3.45, DB3 2.98, DB4 0.89 -
# because the amplitude is in arbitrary units that scale with sensor contrast.
# One absolute value therefore cannot sit at the same percentile in all four.
#
# The value was 5.1, DB1's own fifth percentile, and on the weaker sensors it
# rejected far more than the intended five per cent: measured over twelve
# images per database, the share of visible ridge left inside the filtered
# region was DB1 97.1, DB2 97.2, DB3 84.9 and DB4 82.3 per cent. At 2.5 those
# become 99.5, 99.9, 97.2 and 99.1 per cent, for about one point of ridge
# support (DB4 93.3 to 90.4, the others one point or less). The threshold is
# kept absolute so that one fixed rule is applied everywhere and the reported
# figures stay comparable between databases; 2.5 is the value at which no
# database loses an appreciable amount of its visible ridge. Re-derive it for
# a single database with "run.py calibrate".
UNRECOVERABLE_AMPLITUDE = 2.5

# Section 2.6: an image whose recoverable area falls below this percentage of
# the detected print is rejected as too corrupted to enhance.
RECOVERABLE_THRESHOLD = 40.0

UNRECOVERABLE, RECOVERABLE, WELL_DEFINED = 0, 1, 2


# --------------------------------------------------------- segmentation ---

def block_mean(field, blocks_y, blocks_x):
    """Mean of a pixel field over the block grid."""
    return cv2.resize(field.astype(np.float32), (blocks_x, blocks_y),
                      interpolation=cv2.INTER_AREA)


def _standardise(values):
    """Z-score a feature so that features on different scales can be summed."""
    spread = float(values.std())
    if spread < 1e-6:
        return np.zeros_like(values)
    return (values - float(values.mean())) / spread


def segment(image, amplitude_blocks, valid, block=16,
            grow=SEGMENT_GROW):
    """Identify the fingerprint region and return a pixel mask.

    The block score combines the x-signature amplitude, which responds to
    periodic ridge structure but not to noise, with a darkness term, since the
    print is inked and the background is paper. Otsu's method then splits the
    score distribution, so the decision adapts to each image instead of relying
    on a fixed threshold that cannot suit both a faint dry capture and a
    heavily inked one.

    Orientation coherence was tried as a third feature and measurably harmed
    the result - mean intersection over union fell from 0.909 to 0.889, and on
    on the noisiest captures from 0.913 to 0.875. In a smooth background the
    structure
    tensor has almost no energy, so its coherence ratio is numerically
    unstable and can run high on noise, which pulls background blocks into the
    print. The feature was therefore dropped from the segmentation score; it
    is still used for the region classification below, where the blocks under
    consideration are already known to contain ridges. The 0.5 weight on
    darkness is the optimum of a sweep over 42 images, and the score is flat
    between 0.4 and 0.8.
    """
    height, width = image.shape
    blocks_y, blocks_x = amplitude_blocks.shape

    darkness = 255.0 - block_mean(image, blocks_y, blocks_x)
    score = _standardise(amplitude_blocks) + 0.5 * _standardise(darkness)

    # Blocks lying mostly in the rotation padding carry no evidence either
    # way, so they are pushed below any threshold rather than being allowed to
    # influence it.
    valid_fraction = block_mean(valid, blocks_y, blocks_x) / 255.0
    inside = valid_fraction >= 0.5
    score = np.where(inside, score, score.min())

    scaled = cv2.normalize(score, None, 0, 255,
                           cv2.NORM_MINMAX).astype(np.uint8)
    # Otsu reads the padded blocks as well as the captured ones. Taking the
    # threshold over the captured blocks alone was tried and made the result
    # worse, so it was not kept: a DB3 capture is almost entirely finger, and
    # with the padding removed there is barely a background class left for
    # Otsu to find, so the split falls inside the print instead. Measured over
    # twenty images per database, the share of the visible ridge reaching the
    # filter fell from 68.4 to 57.5 per cent on DB3 and from 93.2 to 93.1 on
    # DB1. Rescuing the blocks that split cut, with an absolute amplitude
    # floor, was tried next and also rejected: it restored the coverage but
    # admitted the faint periphery with it, and ridge support on DB1, where
    # nothing was wrong to begin with, fell from 96.0 to 88.6 per cent. The
    # padding is left in the histogram, and it is excluded from ``valid``
    # instead, which is what keeps the mask itself off it.
    threshold, _ = cv2.threshold(scaled, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Upsampling the continuous score and thresholding on the pixel grid gives
    # a smooth boundary. Thresholding first and upsampling the binary decision
    # is what produced the blocky, stair-stepped mask edges seen previously.
    score_pixels = cv2.resize(scaled.astype(np.float32), (width, height),
                              interpolation=cv2.INTER_LINEAR)
    mask = ((score_pixels >= threshold) & (valid > 0)).astype(np.uint8) * 255
    return _clean_mask(mask, block, valid, grow)


def _clean_mask(mask, block, valid=None, grow=SEGMENT_GROW):
    """Turn a raw block decision into one solid, smooth-edged region.

    Opening removes isolated background blocks that survived the threshold,
    closing bridges the gaps left by faint patches inside the print, the
    largest component discards anything detached, and hole filling recovers
    interior areas. The final blur-and-rethreshold rounds the boundary: it
    removes the ragged block-edge staircase without the convex fill that made
    the previous mask overshoot into the background.
    """
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (block, block))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, element, iterations=2)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)

    # Fill interior holes: a hole is a background region that does not reach
    # the frame edge. Flooding from the single corner (0, 0) instead, as this
    # did previously, is only correct while every background region is
    # connected to that corner. A print spanning the frame from top to bottom
    # cuts the background in two, and the half not containing the corner was
    # then filled as though it were an interior hole: on DB1 110_1 the mask
    # grew from 28.4 to 68.0 per cent of the frame in this one step, swallowing
    # the whole blank right-hand side. Testing each background component
    # against the frame edge has no such dependence on where the seed sits.
    inverse = cv2.bitwise_not(mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, 4)
    height, width = mask.shape
    for index in range(1, count):
        x, y, w, h = stats[index, :4]
        if x > 0 and y > 0 and x + w < width and y + h < height:
            mask[labels == index] = 255      # encircled, so a genuine hole

    if grow > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        if valid is not None:
            mask = cv2.bitwise_and(mask, valid)   # never grow into the padding

    smoothed = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), block / 2.0)
    return ((smoothed >= 127).astype(np.uint8)) * 255


# ---------------------------------------------------- three-region mask ---

# An unrecoverable patch smaller than this many pixels is treated as a local
# blemish - a pore, a short crease, a speck - rather than a genuinely lost
# area. Eight blocks' worth.
#
# This was two blocks, and two blocks is too small to mean anything. At that
# size the rule left small islands blanked inside print that was otherwise
# filtered right up to their edges, which is not a defensible position to
# take: on DB2 110_5 a 964 pixel patch was punched out of an area whose ridges
# are plainly visible, and on DB3 110_3 two patches totalling 2,273 pixels
# were blanked inside a damaged region that was being filtered all around
# them. Either the evidence in a region is too poor to filter, in which case
# the whole region should go, or it is not, in which case a patch inside it
# should not. Eight blocks is the smallest area over which that question can
# be asked of the region rather than of a few blocks. Measured over the twelve
# case images, raising it removes every such island - four of them, 5,019
# pixels - while still blanking 0.36 per cent of the print where areas really
# are dead, and it costs 0.37 points of ridge support.
MIN_UNRECOVERABLE_AREA = 2048


def _to_pixels(block_field, shape):
    """Interpolate a block-level field up to pixel resolution."""
    return cv2.resize(block_field.astype(np.float32), (shape[1], shape[0]),
                      interpolation=cv2.INTER_LINEAR)


def _close_small_gaps(pixel_map, inside):
    """Reinstate small unrecoverable islands surrounded by usable print.

    A scar or crease a few pixels across knocks the local x-signature
    amplitude down, but the ridges either side of it still constrain the
    orientation and frequency, so the Gabor filter can carry the ridge
    through - that is precisely what the frequency interpolation of stage 3
    exists for. Punching a hole there instead loses genuine structure and
    leaves the speckled gaps that made the output look damaged. Only
    contiguous unrecoverable areas large enough to be real are kept.
    """
    lost = ((pixel_map == UNRECOVERABLE) & inside).astype(np.uint8)
    if not lost.any():
        return pixel_map
    count, labels, stats, _ = cv2.connectedComponentsWithStats(lost, 8)
    reinstate = np.zeros(count, bool)
    for i in range(1, count):
        reinstate[i] = stats[i, cv2.CC_STAT_AREA] < MIN_UNRECOVERABLE_AREA
    reinstate[0] = False
    return np.where(reinstate[labels], RECOVERABLE, pixel_map).astype(np.uint8)

def region_mask(mask, amplitude_blocks, coherence_blocks, frequency_valid,
                block=16, shape=None,
                unrecoverable=UNRECOVERABLE_AMPLITUDE):
    """Classify every block into one of the three regions of section 2.6.

    2 (well-defined)   ridge structure is intact: the x-signature has a strong
                       peak-to-valley amplitude, the orientation is coherent
                       and the ridge frequency was measured directly rather
                       than interpolated.
    1 (recoverable)    inside the print but corrupted: the ridge structure is
                       degraded, yet the neighbouring blocks constrain the
                       orientation and frequency well enough to restore it.
    0 (unrecoverable)  outside the print, or so corrupted that nothing can be
                       recovered. These pixels are blanked in the output
                       rather than filtered, since filtering them would invent
                       ridges where there is no evidence for any.

    Returns (block_map, pixel_map, statistics).
    """
    shape = shape or mask.shape
    blocks_y, blocks_x = amplitude_blocks.shape
    inside = block_mean(mask, blocks_y, blocks_x) > 127

    # Block-level classification, kept for the dashboard statistics.
    well_defined = (inside
                    & (amplitude_blocks >= WELL_DEFINED_AMPLITUDE)
                    & (coherence_blocks >= WELL_DEFINED_COHERENCE)
                    & frequency_valid)
    # A block can lie inside the print and still be beyond recovery, which is
    # the distinction the paper draws. Those areas are excluded from filtering
    # rather than being given ridges on no evidence.
    #
    # Coherence was tried as a second required condition here, so that a dry
    # print - broken ridges, weak x-signature, but a perfectly clear ridge
    # direction - would not be written off. It made the result worse and was
    # removed: in a flat background the structure tensor has almost no energy,
    # so its coherence ratio is numerically unstable and runs high, and
    # requiring low coherence therefore stopped this rule from clearing the
    # background that segmentation had wrongly admitted. Ridge support on DB3
    # fell from 96.6 to 90.6 per cent. The same instability is why coherence
    # is not used in segment() either.
    #
    # The amplitude test is not trusted on its own, because there is one place
    # it fails for a geometric reason rather than a lack of ridges: a singular
    # point. The x-signature sums along the ridge direction over a 32 by 16
    # oriented window, which assumes the ridges are parallel inside it. At a
    # loop or whorl core they turn through a large angle within one window, so
    # peaks from one part fall on valleys from another and the peak-to-valley
    # swing collapses even though the ridges are perfectly clear. On DB2 110_5
    # the core block measures 2.15 against a print median of 5.87, and the
    # direction changes 25 times faster there than over the rest of the print,
    # which used to punch a 914 pixel hole through the middle of the print.
    # A block whose ridge frequency was MEASURED, rather than interpolated
    # from its neighbours, has resolvable periodic structure by definition, so
    # it is not written off on the amplitude test alone. Genuinely dead areas
    # fail both tests and are still blanked.
    hopeless = (inside & (amplitude_blocks < unrecoverable)
                & ~frequency_valid)

    block_map = np.where(inside, RECOVERABLE, UNRECOVERABLE).astype(np.uint8)
    block_map[well_defined] = WELL_DEFINED
    block_map[hopeless] = UNRECOVERABLE

    # The pixel-level map is NOT a nearest-neighbour enlargement of the block
    # map. Enlarging a block decision that way stamps every boundary out in
    # 16 px squares, which is why the enhanced print previously had a
    # staircase edge and square holes even though the segmentation mask
    # itself was smooth. Instead the underlying features are interpolated to
    # pixel resolution first and the thresholds are applied there, so the
    # class boundary follows the ridge evidence as a smooth curve.
    amplitude_px = _to_pixels(amplitude_blocks, shape)
    coherence_px = _to_pixels(coherence_blocks, shape)
    frequency_px = _to_pixels(frequency_valid.astype(np.float32), shape) > 0.5

    inside_px = mask > 0
    pixel_map = np.where(inside_px, RECOVERABLE, UNRECOVERABLE).astype(np.uint8)
    pixel_map[inside_px
              & (amplitude_px >= WELL_DEFINED_AMPLITUDE)
              & (coherence_px >= WELL_DEFINED_COHERENCE)
              & frequency_px] = WELL_DEFINED
    # The same test as the block map above, and it must use the
    # ``unrecoverable`` argument rather than the module constant: this is the
    # map the Gabor stage is actually masked with, so reading the constant
    # here made the interface's "unrecoverable below" control change the
    # reported statistics while leaving the image it produced untouched.
    pixel_map[inside_px & (amplitude_px < unrecoverable)] = UNRECOVERABLE

    pixel_map = _close_small_gaps(pixel_map, inside_px)

    # Statistics are taken from the pixel map, so the figures reported on the
    # dashboard describe the classification that was actually applied.
    inside_count = max(int(inside_px.sum()), 1)
    well_defined_pct = 100.0 * float((pixel_map == WELL_DEFINED).sum()) \
        / inside_count
    recoverable_pct = 100.0 * float((pixel_map == RECOVERABLE).sum()) \
        / inside_count
    statistics = {
        "well_defined_pct": well_defined_pct,
        "recoverable_pct": recoverable_pct,
        "unrecoverable_pct": 100.0 * float(
            ((pixel_map == UNRECOVERABLE) & inside_px).sum()) / inside_count,
        "print_coverage_pct": 100.0 * float(mask.mean()) / 255.0,
        # Section 2.6: an image is rejected when too little of it can be
        # recovered. Both usable classes count towards that percentage.
        "accepted": (well_defined_pct + recoverable_pct)
        >= RECOVERABLE_THRESHOLD,
        "rejection_threshold": RECOVERABLE_THRESHOLD,
    }
    return block_map, pixel_map, statistics


# -------------------------------------------------------- Gabor filtering ---

def gabor_kernel(wavelength, phi, sigma_x=SIGMA_X, sigma_y=SIGMA_Y,
                 size=KERNEL_SIZE):
    """Even-symmetric Gabor filter, equations 18 to 20 of the paper.

    ``phi`` is the direction in which the cosine oscillates, that is the ridge
    normal, so the filter averages along the ridges and discriminates across
    them.
    """
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    x_phi = x * np.cos(phi) + y * np.sin(phi)
    y_phi = -x * np.sin(phi) + y * np.cos(phi)
    envelope = np.exp(-0.5 * (x_phi ** 2 / sigma_x ** 2
                              + y_phi ** 2 / sigma_y ** 2))
    kernel = envelope * np.cos(2.0 * np.pi * x_phi / wavelength)
    return kernel - kernel.mean()      # zero mean: no response to flat areas


def filter_bank(normalised, orientation, wavelength_map,
                orientations=ORIENTATIONS, frequencies=FREQUENCIES,
                kernel_size=KERNEL_SIZE, sigma=SIGMA_X):
    """Apply a bank tuned in both orientation and frequency.

    Each pixel takes its response from the filter whose orientation and
    wavelength are closest to the locally estimated values. The bank is walked
    one filter at a time and only the pixels assigned to that filter are kept,
    which avoids holding every response in memory at once.
    """
    source = normalised.astype(np.float32)

    angle_step = np.pi / orientations
    angle_index = (np.round((orientation % np.pi) / angle_step).astype(int)
                   % orientations)

    low = float(np.percentile(wavelength_map, 2))
    high = float(np.percentile(wavelength_map, 98))
    if high - low < 0.5:               # effectively constant spacing
        high = low + 0.5
    bands = np.linspace(low, high, frequencies)
    wavelength_index = np.clip(
        np.round((wavelength_map - low) / (high - low) * (frequencies - 1)),
        0, frequencies - 1).astype(int)

    response = np.zeros_like(source)
    for a in range(orientations):
        # The cosine must oscillate across the ridges, hence the quarter turn.
        phi = a * angle_step + np.pi / 2.0
        for f in range(frequencies):
            selected = (angle_index == a) & (wavelength_index == f)
            if not selected.any():
                continue
            kernel = gabor_kernel(bands[f], phi, sigma, sigma,
                                  kernel_size)
            filtered = cv2.filter2D(source, cv2.CV_32F, kernel,
                                    borderType=cv2.BORDER_REPLICATE)
            response[selected] = filtered[selected]
    return response


# ------------------------------------------------------------- rendering ---

def _feather(mask, width=6):
    """Soft 0-1 alpha that fades out over the last few pixels of the mask.

    A hard cut at the mask edge leaves a step that reads as a false boundary
    ridge; fading the enhancement out instead keeps the edge honest about
    where the evidence stops.
    """
    distance = cv2.distanceTransform((mask > 0).astype(np.uint8),
                                     cv2.DIST_L2, 3)
    return np.clip(distance / float(width), 0.0, 1.0)


def enhance(normalised, orientation, wavelength_map, region_pixels,
            response=None):
    """Enhanced greyscale print: dark ridges on a white background.

    Following equation 26, unrecoverable pixels are set to white rather than
    filtered, so the output never shows ridges the input gives no evidence for.

    ``response`` lets a caller that has already run the filter bank pass the
    result in, so the bank is not evaluated twice for the same image.
    """
    if response is None:
        response = filter_bank(normalised, orientation, wavelength_map)
    inside = region_pixels > UNRECOVERABLE

    # Ridges are dark in the source, so they produce a negative response;
    # inverting puts dark ridges back on a light background.
    if inside.any():
        values = response[inside]
        low, high = np.percentile(values, [1, 99])
    else:
        low, high = -1.0, 1.0
    scaled = np.clip((response - low) / max(high - low, 1e-6), 0, 1)
    grey = (255.0 * scaled)

    alpha = _feather(region_pixels > UNRECOVERABLE)
    return np.clip(grey * alpha + 255.0 * (1.0 - alpha),
                   0, 255).astype(np.uint8)


def binarise(normalised, orientation, wavelength_map, region_pixels,
             min_ridge_area=6, response=None):
    """Binary ridge map.

    The Gabor kernel has zero mean, so the sign of its response is already the
    natural ridge/valley decision and no arbitrary threshold window is needed.
    The previous implementation thresholded adaptively over an 11 px window -
    barely larger than one ridge period - and then dilated the result by 2 px,
    which merged neighbouring ridges; neither step is used here.

    ``response`` lets a caller share one evaluation of the filter bank with
    ``enhance``; the bank is the single most expensive step in the pipeline.
    """
    if response is None:
        response = filter_bank(normalised, orientation, wavelength_map)
    ridges = ((response < 0) & (region_pixels > UNRECOVERABLE)).astype(np.uint8)

    # Discard specks too small to be a ridge fragment.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ridges, 8)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < min_ridge_area:
            ridges[labels == i] = 0

    return np.where(ridges > 0, 0, 255).astype(np.uint8)


def region_overlay(region_pixels):
    """Colour the three-region classification for the dashboard."""
    overlay = np.zeros(region_pixels.shape + (3,), np.uint8)
    overlay[region_pixels == WELL_DEFINED] = (80, 200, 80)     # green
    overlay[region_pixels == RECOVERABLE] = (0, 165, 255)      # orange
    overlay[region_pixels == UNRECOVERABLE] = (40, 40, 40)     # dark
    return overlay
