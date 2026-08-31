# Extra effort: Reporting - automated export of results into PDF format.
"""Builds a PDF report for one enhanced fingerprint, or for a batch of them.

The report records what the system did and what it measured: the input beside
the enhanced result, the intermediate stages, the three-region classification,
the dashboard figures, and - when the clean twin of the image is available -
the ground-truth scores. It is produced from the same result dictionary the
interface displays, so the exported document cannot drift away from what was
shown on screen.

Only matplotlib is used, through its PdfPages writer, so the export needs no
dependency beyond those the rest of the system already requires.
"""

import os
from datetime import datetime

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")                   # no display needed when exporting
import matplotlib.pyplot as plt         # noqa: E402  (after backend selection)
from matplotlib.backends.backend_pdf import PdfPages   # noqa: E402

from config import MODULES              # noqa: E402

_TITLE = "Fingerprint Enhancement System - Results Report"
_SUBTITLE = ("BMDS2133 Image Processing, Mode B. Method after Hong, Wan and "
             "Jain (1998).")


def _show(axes, image, title):
    """Draw one image panel with a caption and no axis furniture."""
    if image is None:
        axes.axis("off")
        return
    if image.ndim == 3:
        axes.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        axes.imshow(image, cmap="gray", vmin=0, vmax=255)
    axes.set_title(title, fontsize=9)
    axes.axis("off")


def _summary_lines(result, name, scores=None):
    """The dashboard figures, as text lines for the report."""
    stats = result.get("region_stats", {})
    lines = [
        f"Image: {name}",
        f"Ridge wavelength: {result['wavelength']:.2f} px "
        f"(directly measured in {result['frequency_valid_pct']:.0f}% of blocks)",
        f"Estimated input noise: sigma {result['noise_sigma']:.1f} grey levels",
        f"Impulse pixels repaired: {result['impulse_pct']:.2f}%",
        f"Print coverage: {stats.get('print_coverage_pct', float('nan')):.1f}%"
        " of the frame",
        f"Well-defined regions: "
        f"{stats.get('well_defined_pct', float('nan')):.1f}% of the print",
        f"Recoverable regions: "
        f"{stats.get('recoverable_pct', float('nan')):.1f}% of the print",
        f"Quality verdict: "
        f"{'accepted' if stats.get('accepted') else 'rejected'} "
        f"(threshold {stats.get('rejection_threshold', 40):.0f}% well-defined,"
        " Hong, Wan and Jain 1998, section 2.6)",
    ]
    if scores:
        lines += [
            "",
            "Measured against the clean reference twin:",
            f"  Segmentation IoU: {scores['segmentation_iou']:.3f}",
            f"  Ridge precision: {scores['ridge_precision']:.3f} "
            "(share of enhanced ridges that are genuine)",
            f"  Ridge recall: {scores['ridge_recall']:.3f} "
            "(share of genuine ridges recovered)",
            f"  Ridge F1: {scores['ridge_f1']:.3f}",
        ]
    return lines


def _cover_page(pdf, subtitle_lines):
    figure = plt.figure(figsize=(8.27, 11.69))       # A4 portrait
    figure.text(0.5, 0.80, _TITLE, ha="center", fontsize=17, weight="bold")
    figure.text(0.5, 0.755, _SUBTITLE, ha="center", fontsize=9.5, wrap=True)
    figure.text(0.5, 0.71,
                datetime.now().strftime("Generated %d %B %Y at %H:%M"),
                ha="center", fontsize=9, color="0.35")

    figure.text(0.09, 0.63, "Pipeline modules", fontsize=12, weight="bold")
    y = 0.595
    for module, chain in MODULES.items():
        figure.text(0.09, y, module, fontsize=10, weight="bold")
        figure.text(0.11, y - 0.022, chain, fontsize=8.5, color="0.3",
                    wrap=True)
        y -= 0.062

    figure.text(0.09, y - 0.02, "Summary", fontsize=12, weight="bold")
    y -= 0.055
    for line in subtitle_lines:
        figure.text(0.09, y, line, fontsize=9, family="monospace"
                    if line.startswith("  ") else None)
        y -= 0.021
    pdf.savefig(figure)
    plt.close(figure)


def _result_pages(pdf, result, name):
    """One page of before/after, one of the intermediate stages."""
    figure, axes = plt.subplots(1, 3, figsize=(11.69, 4.6))
    figure.suptitle(f"{name} - enhancement result", fontsize=12)
    _show(axes[0], result["input"], "Input")
    _show(axes[1], result["enhanced"], "Enhanced (greyscale)")
    _show(axes[2], result["binary"], "Binary ridge map")
    figure.tight_layout()
    pdf.savefig(figure)
    plt.close(figure)

    stages = result.get("stages")
    if stages:
        figure, axes = plt.subplots(2, 3, figsize=(11.69, 8.0))
        figure.suptitle(f"{name} - pipeline stages", fontsize=12)
        for axis, (title, image) in zip(axes.ravel(), stages.items()):
            _show(axis, image, title)
        for axis in axes.ravel()[len(stages):]:
            axis.axis("off")
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)


def _validation_page(pdf, overlay, agreement, name):
    figure, axes = plt.subplots(1, 1, figsize=(8.27, 8.0))
    _show(axes, overlay, f"{name} - ridge validation overlay")
    figure.text(0.5, 0.06,
                f"Green: the enhanced ridge follows a genuine ridge in the "
                f"input. Red: no support in the input.\n"
                f"Ridge agreement: {agreement:.1f}%",
                ha="center", fontsize=9.5)
    figure.tight_layout(rect=(0, 0.10, 1, 1))
    pdf.savefig(figure)
    plt.close(figure)


def export_single(result, name, out_path, overlay=None, agreement=None,
                  scores=None):
    """Write the report for one enhanced image. Returns the file path."""
    directory = os.path.dirname(os.path.abspath(out_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with PdfPages(out_path) as pdf:
        _cover_page(pdf, _summary_lines(result, name, scores))
        _result_pages(pdf, result, name)
        if overlay is not None:
            _validation_page(pdf, overlay, agreement or 0.0, name)
    return out_path


def export_batch(entries, out_path, summary_lines=None):
    """Write one report covering several enhanced images.

    ``entries`` is a sequence of (name, result) pairs.
    """
    directory = os.path.dirname(os.path.abspath(out_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with PdfPages(out_path) as pdf:
        header = summary_lines or [f"Images processed: {len(entries)}"]
        _cover_page(pdf, header)
        for name, result in entries:
            _result_pages(pdf, result, name)
    return out_path


def export_contact_sheet(entries, out_path, columns=4):
    """Write a compact before/after grid for a batch, one page per block.

    This is the view that makes a bulk run reviewable at a glance, which a
    per-image report of fifty pages does not.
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
                _show(axes[row * 2 + 1][column], result["binary"], "enhanced")
            for index in range(len(block), rows * columns):
                row, column = divmod(index, columns)
                axes[row * 2][column].axis("off")
                axes[row * 2 + 1][column].axis("off")
            figure.tight_layout()
            pdf.savefig(figure)
            plt.close(figure)
    return out_path
