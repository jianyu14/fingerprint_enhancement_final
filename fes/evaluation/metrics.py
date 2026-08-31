# Evaluation - quantitative measures of enhancement quality.
"""Performance metrics for the end-to-end pipeline (Mode B).

The question this module answers is not "does the output look sharper" but
"does the output reproduce the ridge structure that is actually there". Every
measure below is taken against ground truth recovered from the clean twin of
the image being enhanced, so a system that fabricated plausible-looking ridges
would score badly rather than well.

    segmentation_iou    is the print region found correctly, without cutting
                        into the print or leaking into the background
    ridge_precision     what fraction of the enhanced ridge pixels lie on a
                        true ridge; this is the fabrication check
    ridge_recall        what fraction of the true ridge pixels were recovered;
                        this is the lost-detail check
    ridge_f1            the balance of the two
    coverage_error      enhanced ridge coverage against true ridge coverage;
                        this is the merging check, since ridges merged into
                        one thick ridge show up immediately as inflated
                        coverage
    psnr, ssim          the conventional full-reference pair, computed on the
                        enhanced greyscale against the ground-truth print
"""

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# A recovered ridge is counted as correct if it lies within this many pixels
# of a true ridge. One pixel absorbs interpolation and rounding in the
# de-rotation; it is far tighter than half a ridge period (about 4 px), so it
# cannot let a ridge match its neighbour by accident.
_TOLERANCE = 1


def _dilate(binary, radius):
    if radius <= 0:
        return binary > 0
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate((binary > 0).astype(np.uint8), element) > 0


def segmentation_iou(predicted_mask, true_mask):
    """Intersection over union of the detected print region."""
    predicted = predicted_mask > 0
    truth = true_mask > 0
    union = int((predicted | truth).sum())
    if union == 0:
        return float("nan")
    return float((predicted & truth).sum()) / union


def segmentation_errors(predicted_mask, true_mask):
    """Over-segmentation and under-segmentation, as fractions of the print.

    Reported separately because the two failures matter differently: leaking
    into the background invents ridges, whereas cutting into the print
    discards real ones.
    """
    predicted = predicted_mask > 0
    truth = true_mask > 0
    area = max(int(truth.sum()), 1)
    return {
        "background_leak": float((predicted & ~truth).sum()) / area,
        "print_cut": float((~predicted & truth).sum()) / area,
    }


def ridge_agreement(enhanced_binary, true_ridges, claimed_region, true_region,
                    tolerance=_TOLERANCE):
    """Precision, recall and F1 of the enhanced ridges against true ridges.

    Both directions are needed. Precision alone would reward a system that
    drew very few, very safe ridges; recall alone would reward one that
    flooded the image with ridges. Only the pair together shows that the
    structure was reproduced.

    The two are measured over deliberately different domains. Precision is
    measured over the region the system claims to have enhanced, since that is
    where it is making assertions. Recall is measured over the whole true
    print, NOT over the claimed region: were it confined to the claimed region
    as well, a system could raise both scores simply by declaring more of the
    print unrecoverable and never being charged for the ridges it abandoned.
    Scoring recall over the full print makes discarding print area cost
    exactly what it should.
    """
    predicted = (enhanced_binary < 128) & (claimed_region > 0)
    truth = (true_ridges > 0) & (true_region > 0)

    truth_near = _dilate(truth, tolerance)
    predicted_near = _dilate(predicted, tolerance)

    predicted_count = max(int(predicted.sum()), 1)
    truth_count = max(int(truth.sum()), 1)

    precision = float((predicted & truth_near).sum()) / predicted_count
    recall = float((truth & predicted_near).sum()) / truth_count
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 else 0.0)
    return {"ridge_precision": precision, "ridge_recall": recall,
            "ridge_f1": f1}


def _ridge_coverage(binary_ridges, mask):
    """Fraction of the print region occupied by ridge pixels."""
    region = mask > 0
    area = int(region.sum())
    if area == 0:
        return float("nan")
    return float(((binary_ridges > 0) & region).sum()) / area


def coverage_error(enhanced_binary, true_ridges, region_mask):
    """Relative difference in ridge coverage between output and ground truth.

    In a parallel ridge field the fraction of the area covered by ridges is
    the ridge width divided by the ridge spacing. Merging two ridges into one
    thick ridge therefore inflates the coverage, and dropping ridges deflates
    it, so a value near zero means the ridge population and thickness were
    both preserved. This is the check that the output has not simply been
    boldened into a smaller number of fatter ridges.
    """
    predicted = _ridge_coverage(enhanced_binary < 128, region_mask)
    truth = _ridge_coverage(true_ridges > 0, region_mask)
    if not np.isfinite(predicted) or not np.isfinite(truth) or truth <= 0:
        return float("nan")
    return float((predicted - truth) / truth)


def full_reference(enhanced, clean, mask):
    """PSNR and SSIM of the enhanced print against the clean twin.

    Both are computed inside the print region only. Over the whole frame the
    large white background would dominate and every method would score well
    regardless of what it did to the ridges.
    """
    region = mask > 0
    if not region.any():
        return {"psnr": float("nan"), "ssim": float("nan")}
    ys, xs = np.where(region)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = clean[y0:y1, x0:x1]
    b = enhanced[y0:y1, x0:x1]
    return {
        "psnr": float(peak_signal_noise_ratio(a, b, data_range=255)),
        "ssim": float(structural_similarity(a, b, data_range=255)),
    }


def evaluate(result, true_mask, true_ridges, clean=None):
    """All metrics for one enhanced image."""
    mask = result["mask"]
    region = result["region_map"] > 0

    scores = {
        "segmentation_iou": segmentation_iou(mask, true_mask),
        "wavelength_px": result["wavelength"],
    }
    scores.update(segmentation_errors(mask, true_mask))
    claimed = region.astype(np.uint8) * 255
    scores.update(ridge_agreement(result["binary"], true_ridges, claimed,
                                  true_mask))
    # Ridge coverage is compared where both sides made a claim, since a region
    # only one of them covers carries no information about ridge thickness.
    shared = (region & (true_mask > 0)).astype(np.uint8) * 255
    scores["coverage_error"] = coverage_error(result["binary"], true_ridges,
                                              shared)
    if clean is not None:
        scores.update(full_reference(result["enhanced"], clean, shared))
    stats = result.get("region_stats", {})
    scores["well_defined_pct"] = stats.get("well_defined_pct", float("nan"))
    scores["print_coverage_pct"] = stats.get("print_coverage_pct", float("nan"))
    return scores
