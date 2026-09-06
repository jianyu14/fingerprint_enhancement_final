# Team integration - the complete end-to-end fingerprint enhancement pipeline.
"""Chains the four member modules into one working solution (Mode B).

    raw image
      -> M1  padding detection, switching median, adaptive non-local means,
             contrast stretch, Hong-Wan-Jain normalisation
      -> M2  block ridge orientation field, smoothed in the doubled-angle
             domain at block level
      -> M3  block ridge frequency image via the x-signature, with
             interpolation of invalid blocks
      -> M4  segmentation, three-region mask, then a Gabor bank tuned to the
             local orientation AND the local frequency
      -> enhanced greyscale print and binary ridge map

Order rationale
---------------
This is the order given in section 2.2 of Hong, Wan and Jain (1998):
normalise, orientation, frequency, region mask, filter. The region mask comes
*after* orientation and frequency because the features that decide whether a
block is recoverable - the shape of its x-signature and the coherence of its
orientation - are by-products of those two stages. An earlier version of this
pipeline segmented first, using raw block variance, which cannot distinguish
dense speckle from ridge texture and therefore classified whole noisy
backgrounds as print.

Reference:
    L. Hong, Y. Wan and A. Jain, "Fingerprint image enhancement: Algorithm and
    performance evaluation", IEEE TPAMI, 20(8), 1998, pp. 777-789.
"""

import cv2
import numpy as np

from .config import DEFAULT_CONFIG
from .modules import m1_preprocess as m1
from .modules import m2_orientation as m2
from .modules import m3_frequency as m3
from .modules import m4_gabor as m4
from .shared import dataset
from .shared.calibration import calibrate


def _in_print_pct(block_flags, mask, block):
    """Percentage of the blocks inside the print for which a flag is set."""
    inside = m4.block_mean(mask, *block_flags.shape) > 127
    if not inside.any():
        return 0.0
    return 100.0 * float(block_flags[inside].mean())


def run_file(path, cfg=None, want_stages=False):
    """Read an image from disk, calibrate it, and run the pipeline.

    This is the single path from a file to a result. The application, the
    command line and the evaluation all call it, so the read-calibrate-enhance
    sequence is defined once rather than repeated with small differences.

    The calibration metadata is attached to the result so that the dashboard
    and the report can express measurements in millimetres.
    """
    cfg = cfg or DEFAULT_CONFIG
    calibration = calibrate(dataset.read_raw(path), cfg.calibration)
    result = run(calibration["image"], cfg, want_stages=want_stages,
                 content=calibration["content"])
    result["calibration"] = calibration
    result["source_path"] = path
    return result


def run(image, cfg=None, want_stages=False, content=None):
    """Run the full pipeline on a single greyscale image.

    ``content`` marks where the frame holds real capture, as opposed to the
    border the calibration adds to reach the common grid. It is passed on to
    M1, which folds it into the validity mask every later stage measures over.
    An image that was not calibrated has no such border, and None is correct
    for it.

    Returns a dictionary holding every intermediate product the interface,
    the report and the evaluation harness need.
    """
    tune = (cfg or DEFAULT_CONFIG).tunables

    # M1: clean the image and recover which pixels carry real captured data.
    pre = m1.run(image, tune.denoise_strength, content=content)
    denoised = pre["image"]
    normalised = pre["normalised"]

    # M2: ridge orientation field, estimated and smoothed on the block grid.
    field = m2.run(normalised, tune.block_size)
    block = field["block"]

    # M3: ridge frequency image, plus the x-signature shape features that the
    # region-mask classifier needs.
    freq = m3.run(normalised, field["orientation_blocks"], block)
    wavelength_map = m3.to_pixels(freq["wavelength_blocks"], image.shape)

    # M4: segment the print, classify it into the three regions, then filter
    # only where there is evidence of recoverable ridge structure.
    mask = m4.segment(denoised, freq["amplitude"], pre["valid"], block,
                      tune.segment_grow)
    region_blocks, region_pixels, region_stats = m4.region_mask(
        mask, freq["amplitude"], field["coherence_blocks"], freq["valid"],
        block, image.shape, tune.unrecoverable_amplitude)

    # The Gabor bank is the most expensive step in the pipeline, and the
    # greyscale and binary outputs are two readings of the same filter
    # response, so it is evaluated once and shared rather than twice.
    response = m4.filter_bank(normalised, field["orientation"],
                              wavelength_map,
                              kernel_size=tune.gabor_kernel,
                              sigma=tune.gabor_sigma)
    enhanced = m4.enhance(normalised, field["orientation"], wavelength_map,
                          region_pixels, response=response)
    binary = m4.binarise(normalised, field["orientation"], wavelength_map,
                         region_pixels, response=response)

    result = {
        "input": image,
        "preprocessed": denoised,
        "normalised": normalised,
        "valid": pre["valid"],
        "padding": pre["padding"],
        "noise_sigma": pre["noise_sigma"],
        "impulse_pct": pre["impulse_pct"],
        "orientation": field["orientation"],
        "orientation_blocks": field["orientation_blocks"],
        "coherence": field["coherence"],
        "coherence_blocks": field["coherence_blocks"],
        "wavelength_map": wavelength_map,
        "wavelength": freq["median_wavelength"],
        # Measured over the blocks inside the detected print, not over the
        # whole frame. Averaged over the frame the figure is bounded by the
        # print coverage - a flawless DB1 capture whose print fills 11 per
        # cent of the canvas could never read above 11 per cent - which made
        # it look like a difficulty score when it was mostly reporting how
        # much of the frame the finger happened to occupy.
        "frequency_valid_pct": _in_print_pct(freq["valid"], mask, block),
        "block": block,
        "tunables": tune,
        "mask": mask,
        "region_blocks": region_blocks,
        "region_map": region_pixels,
        "region_stats": region_stats,
        "enhanced": enhanced,
        "binary": binary,
    }
    if want_stages:
        # The stages are the steps BETWEEN the input and the result, in order.
        # The input and the enhanced output are shown separately and at a
        # larger size, so repeating them here would only take up room.
        # These are the intermediate STEPS only. The enhanced greyscale and
        # the binary ridge map are both outputs of the last step rather than
        # steps themselves - the Gabor response is read twice - so they are
        # shown together as results and not tacked onto the end of the chain.
        # The captions are kept short enough to fit under a process-strip
        # panel without being cut, while still carrying that stage's
        # measurement rather than a description of it.
        result["stages"] = [
            ("1. Denoised", denoised,
             f"noise {pre['noise_sigma']:.0f}, "
             f"{pre['impulse_pct']:.0f}% impulse"),
            ("2. Orientation field", m2.visualise(field["orientation"]),
             f"{block} px blocks, coh "
             f"{field['coherence_blocks'].mean():.2f}"),
            ("3. Ridge frequency", m3.visualise(freq["wavelength_blocks"],
                                                image.shape),
             f"{freq['median_wavelength']:.1f} px, "
             f"{_in_print_pct(freq['valid'], mask, block):.0f}% measured"),
            ("4. Region mask", m4.region_overlay(region_pixels),
             f"{region_stats['well_defined_pct']:.0f}% good, "
             f"{region_stats['recoverable_pct']:.0f}% recover"),
        ]
    return result


def region_overlay(result):
    """Colour the three-region classification for the dashboard."""
    return m4.region_overlay(result["region_map"])


def validation_overlay(result):
    """Overlay the enhanced ridges on the denoised input.

    Green marks an enhanced ridge that coincides with a genuine dark ridge in
    the input; red marks one with no support in the input. The reported
    percentage is the fraction of enhanced ridge pixels that are supported,
    which is the check that the enhancement is restoring ridges rather than
    inventing them.
    """
    denoised = result["preprocessed"]
    mask = result["region_map"] > m4.UNRECOVERABLE

    # A ridge in the input is a pixel darker than its local background. The
    # background is estimated with a blur far wider than one ridge period so
    # that the ridges themselves do not bias it.
    background = cv2.GaussianBlur(denoised, (0, 0), 12)
    genuine = (background.astype(np.int16) - denoised.astype(np.int16)) > 8
    genuine = cv2.dilate(genuine.astype(np.uint8),
                         np.ones((3, 3), np.uint8)) > 0

    enhanced_ridge = (result["binary"] < 128) & mask
    overlay = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
    overlay[enhanced_ridge & genuine] = (0, 220, 0)
    overlay[enhanced_ridge & ~genuine] = (0, 0, 255)

    total = max(int(enhanced_ridge.sum()), 1)
    agreement = 100.0 * float((enhanced_ridge & genuine).sum()) / total
    return overlay, agreement
