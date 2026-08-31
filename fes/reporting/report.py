# Extra effort: Reporting - automated export of results into PDF format.
"""Builds a PDF that walks the enhancement from input to final result.

The document is deliberately progressive rather than a dump of images. It
opens with the input beside the finished result and the headline readings, so
the outcome is visible immediately; then it takes the process one stage at a
time, each stage showing what that stage produced together with the numbers it
measured; then it closes with the evidence that the result is faithful and the
quality verdict.

It is produced from the same result the interface displays, so the exported
document cannot drift away from what was shown on screen.
"""

import os
from datetime import datetime

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")                   # no display needed when exporting
import matplotlib.pyplot as plt         # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages   # noqa: E402

from ..config import MODULES            # noqa: E402

_A4_LANDSCAPE = (11.69, 8.27)
_A4_PORTRAIT = (8.27, 11.69)

_INK = "#0F172A"
_MUTED = "#475569"
_ACCENT = "#0369A1"


# ------------------------------------------------------------- helpers ---

def _wrap(text, width):
    """Split a caption into lines of at most ``width`` characters."""
    words, lines, current = (text or "").split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _show(axes, image, title=None, caption=None):
    """Draw one image panel with an optional title and caption."""
    if image is None:
        axes.axis("off")
        return
    if image.ndim == 3:
        axes.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        axes.imshow(image, cmap="gray", vmin=0, vmax=255)
    if title:
        axes.set_title(title, fontsize=10, color=_INK, weight="bold", pad=6)
    if caption:
        axes.set_xlabel(caption, fontsize=7.5, color=_MUTED, labelpad=6,
                        wrap=True)
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_visible(False)
    else:
        axes.axis("off")


def _heading(figure, text, subtitle=None, y=0.955):
    figure.text(0.5, y, text, ha="center", fontsize=14, weight="bold",
                color=_INK)
    if subtitle:
        figure.text(0.5, y - 0.035, subtitle, ha="center", fontsize=9,
                    color=_MUTED)


def _readings(result, scores=None):
    """The values a reader should be able to interpret without the code."""
    stats = result["region_stats"]
    pixel_mm = result.get("calibration", {}).get("pixel_size_mm")
    spacing = (f"{result['wavelength']:.1f} px"
               + (f"  ({result['wavelength'] * pixel_mm:.2f} mm)"
                  if pixel_mm else ""))
    rows = [
        ("Ridge spacing", spacing,
         "distance between neighbouring ridges"),
        ("Frequency measured directly",
         f"{result['frequency_valid_pct']:.0f}% of blocks",
         "the rest were interpolated from their neighbours"),
        ("Input noise", f"sigma {result['noise_sigma']:.1f} grey levels",
         "estimated from the flattest areas of the image"),
        ("Impulse pixels repaired", f"{result['impulse_pct']:.1f}%",
         "salt-and-pepper corrupted pixels replaced"),
        ("Print coverage",
         f"{stats['print_coverage_pct']:.0f}% of the frame",
         "area identified as fingerprint rather than background"),
        ("Well-defined regions",
         f"{stats['well_defined_pct']:.0f}% of the print",
         "ridge structure intact"),
        ("Recoverable regions",
         f"{stats['recoverable_pct']:.0f}% of the print",
         "degraded but restorable from the surrounding flow"),
        ("Unrecoverable regions",
         f"{stats.get('unrecoverable_pct', 0.0):.0f}% of the print",
         "left blank: no ridge evidence to restore"),
        ("Quality verdict",
         "ACCEPTED" if stats["accepted"] else "REJECTED",
         f"the paper rejects below {stats['rejection_threshold']:.0f}% "
         "recoverable"),
    ]
    if scores:
        rows += [
            ("Ridge precision", f"{scores['ridge_precision']:.3f}",
             "share of enhanced ridges that are genuine"),
            ("Ridge recall", f"{scores['ridge_recall']:.3f}",
             "share of genuine ridges recovered"),
            ("Ridge F1", f"{scores['ridge_f1']:.3f}",
             "the balance of precision and recall"),
            ("Segmentation IoU", f"{scores['segmentation_iou']:.3f}",
             "agreement with the true print outline"),
            ("PSNR", f"{scores.get('psnr', float('nan')):.2f} dB",
             "enhanced greyscale against the clean reference"),
            ("SSIM", f"{scores.get('ssim', float('nan')):.3f}",
             "structural similarity to the clean reference"),
        ]
    return rows


def _table(figure, rows, top=0.62, left=0.08):
    """Draw a label / value / meaning table."""
    y = top
    for label, value, meaning in rows:
        figure.text(left, y, label, fontsize=9, color=_MUTED)
        figure.text(left + 0.30, y, value, fontsize=9.5, color=_INK,
                    weight="bold", family="monospace")
        figure.text(left + 0.52, y, meaning, fontsize=8, color=_MUTED)
        y -= 0.030
    return y


# --------------------------------------------------------------- pages ---

def _page_summary(pdf, result, name, scores, reference=None):
    """Input beside the result, then the readings."""
    figure = plt.figure(figsize=_A4_PORTRAIT)
    _heading(figure, "Fingerprint Enhancement Report",
             f"{name}   ·   "
             + datetime.now().strftime("%d %B %Y, %H:%M"))

    # Laid out as the application lays it out: the input beside the clean
    # reference, and the two outputs beneath that pair.
    top_row = [(result["input"], "Input")]
    if reference is not None:
        top_row.append((reference, "Clean reference"))
    rows = [top_row,
            [(result["enhanced"], "Enhanced (greyscale)"),
             (result["binary"], "Binary ridge map")]]
    for row_index, row in enumerate(rows):
        for index, (image, title) in enumerate(row):
            axes = figure.add_axes([0.10 + index * 0.42,
                                    0.70 - row_index * 0.235, 0.36, 0.185])
            _show(axes, image, title)

    if reference is not None:
        figure.text(0.5, 0.455,
                    "The clean reference is what the result is measured "
                    "against. It is never used to produce the result.",
                    ha="center", fontsize=8, color=_MUTED)
    _table(figure, _readings(result, scores), top=0.415)

    pdf.savefig(figure)
    plt.close(figure)


def _page_process(pdf, result, name):
    """The whole process on one page, in order, each step with its numbers."""
    stages = result.get("stages")
    if not stages:
        return
    figure = plt.figure(figsize=_A4_LANDSCAPE)
    _heading(figure, "How the result was produced",
             "each step, in the order the pipeline applies it")

    panels = [("Input", result["input"], "the image as captured")]
    panels += [(title, image, caption) for title, image, caption in stages]
    panels += [("Output 1: enhanced", result["enhanced"],
                "the enhancement itself, for matching"),
               ("Output 2: binary ridges", result["binary"],
                "ridges isolated, for feature analysis")]

    # Two rows rather than one. Seven panels across a single row leaves each
    # caption too narrow, and the captions carry the measurements, so they
    # cannot be dropped to make room.
    columns = 4
    rows = 2
    width = 0.20
    height = 0.31
    for index, (title, image, caption) in enumerate(panels):
        row, column = divmod(index, columns)
        used = min(columns, len(panels) - row * columns)
        span = used * width + (used - 1) * 0.026
        left = 0.5 - span / 2 + column * (width + 0.026)
        bottom = 0.56 - row * (height + 0.125)
        axes = figure.add_axes([left, bottom, width, height])
        _show(axes, image, title, "\n".join(_wrap(caption, 34)))

    figure.text(0.5, 0.022,
                "Both outputs are read from the same Gabor response, so "
                "neither follows the other. Stage order follows "
                "Hong, Wan and Jain (1998), section 2.2: "
                "normalise, orientation, frequency, region mask, filter.",
                ha="center", fontsize=8.5, color=_MUTED)
    pdf.savefig(figure)
    plt.close(figure)


def _page_regions(pdf, result, name):
    """The region classification, which decides where filtering is applied."""
    from ..modules import m4_gabor as m4

    figure = plt.figure(figsize=_A4_LANDSCAPE)
    _heading(figure, "Where the enhancement was applied",
             "the three-region classification of Hong, Wan and Jain, "
             "section 2.6")

    for index, (image, title, caption) in enumerate((
            (result["input"], "Input", "as captured"),
            (m4.region_overlay(result["region_map"]), "Region classification",
             "green well-defined · orange recoverable · dark unrecoverable"),
            (result["binary"], "Binary ridge map",
             "filtered only where ridge evidence exists"))):
        axes = figure.add_axes([0.05 + index * 0.315, 0.28, 0.28, 0.55])
        _show(axes, image, title, caption)

    stats = result["region_stats"]
    figure.text(0.5, 0.16,
                f"{stats['well_defined_pct']:.0f}% of the print is "
                f"well-defined and {stats['recoverable_pct']:.0f}% is "
                f"recoverable, so the image is "
                f"{'accepted' if stats['accepted'] else 'rejected'}. "
                "Unrecoverable areas are left blank rather than filled, "
                "because there is no evidence there to restore.",
                ha="center", fontsize=9, color=_MUTED, wrap=True)
    pdf.savefig(figure)
    plt.close(figure)


def _page_validation(pdf, result, overlay, agreement, scores):
    """Evidence that the ridges drawn are the ridges that were there."""
    figure = plt.figure(figsize=_A4_PORTRAIT)
    _heading(figure, "Is the result faithful?",
             "enhanced ridges checked against the ridges in the image")

    axes = figure.add_axes([0.14, 0.42, 0.72, 0.46])
    _show(axes, overlay, None,
          "green: the enhanced ridge follows a genuine ridge   ·   "
          "red: no support in the image")

    lines = [f"{agreement:.0f}% of the enhanced ridge pixels are supported "
             "by a ridge in the input."]
    if scores:
        lines += [
            f"Against the clean reference twin: precision "
            f"{scores['ridge_precision']:.3f}, recall "
            f"{scores['ridge_recall']:.3f}, F1 {scores['ridge_f1']:.3f}.",
            "Precision is the share of drawn ridges that are genuine; "
            "recall is the share of genuine ridges recovered."]
    lines.append("A high score here is what distinguishes restoring ridge "
                 "structure from inventing it.")
    y = 0.34
    for line in lines:
        figure.text(0.5, y, line, ha="center", fontsize=9, color=_MUTED,
                    wrap=True)
        y -= 0.035
    pdf.savefig(figure)
    plt.close(figure)


def _page_method(pdf, result):
    """What each module did, and the settings this run used."""
    figure = plt.figure(figsize=_A4_PORTRAIT)
    _heading(figure, "Method and settings",
             "after Hong, Wan and Jain, IEEE TPAMI 20(8), 1998")

    y = 0.86
    for module, chain in MODULES.items():
        figure.text(0.09, y, module, fontsize=10.5, weight="bold",
                    color=_ACCENT)
        figure.text(0.11, y - 0.024, chain, fontsize=8.5, color=_MUTED,
                    wrap=True)
        y -= 0.075

    tunables = result.get("tunables")
    if tunables is not None:
        figure.text(0.09, y, "Settings used for this run", fontsize=10.5,
                    weight="bold", color=_ACCENT)
        y -= 0.035
        for name in tunables.__dataclass_fields__:
            value = getattr(tunables, name)
            shown = "automatic" if value is None else value
            figure.text(0.11, y, name.replace("_", " "), fontsize=8.5,
                        color=_MUTED)
            figure.text(0.52, y, str(shown), fontsize=8.5, color=_INK,
                        family="monospace")
            y -= 0.026
    pdf.savefig(figure)
    plt.close(figure)


# ----------------------------------------------------------------- API ---

def export_single(result, name, out_path, overlay=None, agreement=None,
                  scores=None, reference=None):
    """Write the full report for one enhanced image. Returns the path."""
    directory = os.path.dirname(os.path.abspath(out_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with PdfPages(out_path) as pdf:
        _page_summary(pdf, result, name, scores, reference)
        _page_process(pdf, result, name)
        _page_regions(pdf, result, name)
        if overlay is not None:
            _page_validation(pdf, result, overlay, agreement or 0.0, scores)
        _page_method(pdf, result)
    return out_path


def export_contact_sheet(entries, out_path, columns=4):
    """Write a compact input/result grid for a batch run.

    A fifty-page per-image report is unreadable; this is the view that makes a
    bulk run reviewable at a glance.
    """
    directory = os.path.dirname(os.path.abspath(out_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    per_page = columns * 3
    with PdfPages(out_path) as pdf:
        for start in range(0, len(entries), per_page):
            block = entries[start:start + per_page]
            rows = int(np.ceil(len(block) / columns))
            figure, axes = plt.subplots(rows * 2, columns,
                                        figsize=(2.6 * columns, 3.4 * rows))
            axes = np.atleast_2d(axes)
            for index, (name, result) in enumerate(block):
                row, column = divmod(index, columns)
                _show(axes[row * 2][column], result["input"], name)
                stats = result["region_stats"]
                _show(axes[row * 2 + 1][column], result["binary"],
                      f"{result['wavelength']:.1f} px  ·  "
                      f"{stats['well_defined_pct']:.0f}% well-defined")
            for index in range(len(block), rows * columns):
                row, column = divmod(index, columns)
                axes[row * 2][column].axis("off")
                axes[row * 2 + 1][column].axis("off")
            figure.tight_layout()
            pdf.savefig(figure)
            plt.close(figure)
    return out_path
