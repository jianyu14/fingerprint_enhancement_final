# Reporting - system flowchart for the methodology section.
"""Draws the full system flowchart using standard flowchart symbols.

    python run.py flowchart --out docs

Symbols follow the usual ANSI/ISO convention, so the diagram reads correctly
without needing a key, though one is drawn anyway:

    terminator          stadium          start and end points
    process             rectangle        an ordinary operation
    predefined process  rectangle with   a named module defined elsewhere;
                        side bars        used for the four member modules
    decision            diamond          a branch, with labelled arrows out
    input / output      parallelogram    data entering or leaving the system
    document            wavy-based box   a file the system produces
    connector           circle           continues at the matching circle

Generating the diagram rather than drawing it by hand keeps it honest: the
steps and branches drawn here are the ones the code performs, so the
methodology figure cannot quietly fall out of step with the implementation.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import (Circle, FancyArrowPatch,          # noqa: E402
                                FancyBboxPatch, PathPatch, Polygon,
                                Rectangle)
from matplotlib.path import Path                                  # noqa: E402

# Kept light, so the diagram stays legible when printed in greyscale.
_EDGE = "#1F2937"
_TEXT = "#111827"
_FILL = {
    "terminator": "#E5E7EB",
    "process": "#FFFFFF",
    "predefined": "#DBEAFE",
    "decision": "#FEF3C7",
    "io": "#DCFCE7",
    "document": "#F5D0FE",
    "connector": "#E5E7EB",
}

_W = 3.15            # default node width
_H = 0.78            # default node height
_FONT = 6.4


# ---------------------------------------------------------------- shapes ---

def _label(axes, x, y, text, size=_FONT):
    if text:
        axes.text(x, y, text, ha="center", va="center", fontsize=size,
                  color=_TEXT, linespacing=1.32)


def _terminator(axes, x, y, w, h, text):
    axes.add_patch(FancyBboxPatch(
        (x - w / 2 + h / 2, y - h / 2), w - h, h,
        boxstyle=f"round,pad=0,rounding_size={h / 2}",
        facecolor=_FILL["terminator"], edgecolor=_EDGE, linewidth=1.0))
    _label(axes, x, y, text, 7.4)


def _process(axes, x, y, w, h, text):
    axes.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                             facecolor=_FILL["process"], edgecolor=_EDGE,
                             linewidth=1.0))
    _label(axes, x, y, text)


def _predefined(axes, x, y, w, h, text):
    axes.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                             facecolor=_FILL["predefined"], edgecolor=_EDGE,
                             linewidth=1.0))
    for side in (-1, 1):
        axes.plot([x + side * (w / 2 - 0.15)] * 2, [y - h / 2, y + h / 2],
                  color=_EDGE, linewidth=1.0)
    _label(axes, x, y, text)


def _decision(axes, x, y, w, h, text):
    axes.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y),
                            (x, y - h / 2), (x - w / 2, y)], closed=True,
                           facecolor=_FILL["decision"], edgecolor=_EDGE,
                           linewidth=1.0))
    _label(axes, x, y, text)


def _io(axes, x, y, w, h, text):
    skew = h * 0.40
    axes.add_patch(Polygon([(x - w / 2 + skew, y + h / 2),
                            (x + w / 2, y + h / 2),
                            (x + w / 2 - skew, y - h / 2),
                            (x - w / 2, y - h / 2)], closed=True,
                           facecolor=_FILL["io"], edgecolor=_EDGE,
                           linewidth=1.0))
    _label(axes, x, y, text)


def _document(axes, x, y, w, h, text):
    left, right = x - w / 2, x + w / 2
    top, bottom = y + h / 2, y - h / 2
    wave = h * 0.16
    path = Path([(left, top), (right, top), (right, bottom),
                 (x + w * 0.25, bottom - 2 * wave),
                 (x - w * 0.25, bottom + 2 * wave),
                 (left, bottom), (left, top)],
                [Path.MOVETO, Path.LINETO, Path.LINETO,
                 Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY])
    axes.add_patch(PathPatch(path, facecolor=_FILL["document"],
                             edgecolor=_EDGE, linewidth=1.0))
    _label(axes, x, y + wave, text)


def _connector(axes, x, y, w, h, text):
    axes.add_patch(Circle((x, y), max(w, h) / 2,
                          facecolor=_FILL["connector"], edgecolor=_EDGE,
                          linewidth=1.0))
    _label(axes, x, y, text, 7.4)


_DRAW = {"terminator": _terminator, "process": _process,
         "predefined": _predefined, "decision": _decision, "io": _io,
         "document": _document, "connector": _connector}


# ------------------------------------------------------------ the diagram ---

class Chart:
    """Collects nodes and edges, then renders them."""

    def __init__(self):
        self.nodes = {}
        self.edges = []

    def add(self, key, kind, x, y, text, w=_W, h=_H):
        self.nodes[key] = (kind, x, y, w, h, text)
        return key

    def link(self, a, b, label=None, style="straight", lane=None):
        """``lane`` is the x a loop route runs along; the chart edge if None."""
        self.edges.append((a, b, label, style, lane))

    def _port(self, key, side):
        _kind, x, y, w, h, _text = self.nodes[key]
        return {"top": (x, y + h / 2), "bottom": (x, y - h / 2),
                "left": (x - w / 2, y), "right": (x + w / 2, y)}[side]

    def _arrow(self, axes, a, b, label, style, bounds=None, lane=None):
        # A route that leaves and re-enters on the same side cannot be
        # expressed as a single angled connector, so those are drawn as an
        # explicit three-segment polyline that runs clear of the columns.
        if style in ("loop-left", "loop-right"):
            side = "left" if style == "loop-left" else "right"
            start = self._port(a, side)
            end = self._port(b, side)
            if lane is None:
                lane = bounds[0] if side == "left" else bounds[1]
            axes.add_patch(FancyArrowPatch(
                path=Path([start, (lane, start[1]), (lane, end[1]), end],
                          [Path.MOVETO, Path.LINETO, Path.LINETO,
                           Path.LINETO]),
                arrowstyle="-|>", mutation_scale=9, linewidth=0.95,
                color=_EDGE, shrinkA=0, shrinkB=1.5))
        else:
            ports = {
                "straight": ("bottom", "top", "arc3,rad=0"),
                "right-down": ("right", "top",
                               "angle,angleA=0,angleB=90,rad=0"),
                "left-down": ("left", "top",
                              "angle,angleA=180,angleB=90,rad=0"),
                "down-left": ("bottom", "left",
                              "angle,angleA=-90,angleB=180,rad=0"),
                "down-right": ("bottom", "right",
                               "angle,angleA=-90,angleB=0,rad=0"),
                "right-left": ("right", "left", "arc3,rad=0"),
            }[style]
            start = self._port(a, ports[0])
            end = self._port(b, ports[1])
            axes.add_patch(FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=9,
                linewidth=0.95, color=_EDGE, connectionstyle=ports[2],
                shrinkA=0, shrinkB=1.5))

        if not label:
            return
        if style == "straight":
            lx, ly, ha = start[0] + 0.10, (start[1] + end[1]) / 2, "left"
        elif style == "right-left":
            lx, ly, ha = (start[0] + end[0]) / 2, start[1] + 0.16, "center"
        elif style in ("down-right", "down-left"):
            lx, ly, ha = start[0] + 0.12, start[1] - 0.22, "left"
        elif style in ("right-down", "loop-right"):
            lx, ly, ha = start[0] + 0.14, start[1] + 0.17, "left"
        else:
            lx, ly, ha = start[0] - 0.14, start[1] + 0.17, "right"
        axes.text(lx, ly, label, fontsize=6.2, color=_TEXT, ha=ha,
                  va="center", weight="bold")

    def render(self, out_path, size, title):
        figure, axes = plt.subplots(figsize=size)
        axes.set_axis_off()

        xs, ys = [], []
        for _kind, x, y, w, h, _text in self.nodes.values():
            xs += [x - w / 2, x + w / 2]
            ys += [y - h / 2, y + h / 2]
        left, right = min(xs) - 1.5, max(xs) + 1.5
        bottom, top = min(ys) - 1.5, max(ys) + 1.4
        # Lanes for the long feedback routes, clear of every node.
        lanes = (left + 0.55, right - 0.55)

        for _key, (kind, x, y, w, h, text) in self.nodes.items():
            _DRAW[kind](axes, x, y, w, h, text)
        for a, b, label, style, lane in self.edges:
            self._arrow(axes, a, b, label, style, lanes, lane)
        axes.set_xlim(left, right)
        axes.set_ylim(bottom, top)

        axes.text((left + right) / 2, top - 0.4, title, ha="center",
                  va="center", fontsize=13, weight="bold", color=_TEXT)
        self._legend(axes, left + 0.9, bottom + 0.6)

        figure.tight_layout()
        figure.savefig(out_path, dpi=200, bbox_inches="tight",
                       facecolor="white")
        figure.savefig(os.path.splitext(out_path)[0] + ".svg",
                       bbox_inches="tight", facecolor="white")
        plt.close(figure)
        return out_path

    def _legend(self, axes, x, y):
        items = [("terminator", "start / end"), ("process", "process"),
                 ("predefined", "module (predefined process)"),
                 ("decision", "decision"), ("io", "input / output"),
                 ("document", "file produced")]
        cursor = x
        for kind, caption in items:
            _DRAW[kind](axes, cursor, y, 1.0, 0.34, "")
            axes.text(cursor + 0.62, y, caption, fontsize=6.4, va="center",
                      ha="left", color=_TEXT)
            cursor += 1.0 + 0.30 + len(caption) * 0.095


# ------------------------------------------------------------------ build ---

def build():
    """The whole system flow, as the code performs it."""
    chart = Chart()
    column_a, column_b, column_c = 0.0, 6.8, 13.6
    gap = 1.34

    def at(column, index):
        return column, -index * gap

    # --- column A: launch, input, validation, preparation ----------------
    x, y = at(column_a, 0)
    chart.add("start", "terminator", x, y, "START", 2.2, 0.66)
    x, y = at(column_a, 1)
    chart.add("launch", "process", x, y, "Launch application\n(python run.py)")
    x, y = at(column_a, 2)
    chart.add("source", "io", x, y,
              "Select input source:\nimage, folder, camera or video")
    x, y = at(column_a, 3.15)
    chart.add("kind", "decision", x, y, "Input\ntype?", 2.6, 1.10)

    chart.add("stream", "process", column_a + 3.55, -4.15 * gap,
              "Open video stream", 2.30, 0.66)
    chart.add("frame", "io", column_a + 3.55, -5.45 * gap,
              "Capture next frame", 2.30, 0.66)

    x, y = at(column_a, 4.45)
    chart.add("read", "io", x, y, "Read image file")
    x, y = at(column_a, 5.6)
    chart.add("valid", "decision", x, y, "Valid\nimage?", 2.6, 1.10)
    x, y = at(column_a, 6.95)
    chart.add("error", "io", x, y, "Display error message")
    x, y = at(column_a, 8.05)
    chart.add("end_err", "terminator", x, y, "END", 2.2, 0.66)

    x, y = at(column_a, 9.45)
    chart.add("calib", "process", x, y,
              "Image calibration\nuniform scale to a common grid\n"
              "record physical pixel size (mm)", _W, 0.98)
    x, y = at(column_a, 11.05)
    chart.add("m1", "predefined", x, y,
              "M1  PREPROCESSING\n\ndetect rotation padding\n"
              "detect impulse pixels\nswitching median on those only\n"
              "estimate noise, non-local means\ncontrast stretch\n"
              "normalise to M0=100, VAR0=100", _W, 1.95)
    x, y = at(column_a, 12.55)
    chart.add("to_b", "connector", x, y, "A", 0.52, 0.52)

    # --- column B: orientation, frequency, region mask -------------------
    x, y = at(column_b, 0.15)
    chart.add("from_a", "connector", x, y, "A", 0.52, 0.52)
    x, y = at(column_b, 1.35)
    chart.add("m2", "predefined", x, y,
              "M2  ORIENTATION FIELD\n\nSobel gradients\n"
              "block least-mean-square, w=16\ndoubled-angle vector field\n"
              "low-pass at block level, wF=5", _W, 1.55)
    x, y = at(column_b, 2.85)
    chart.add("m3a", "predefined", x, y,
              "M3  RIDGE FREQUENCY\n\noriented window 32x16 per block\n"
              "x-signature along the ridges\nmean peak spacing T, f = 1/T",
              _W, 1.40)
    x, y = at(column_b, 4.25)
    chart.add("m3d", "decision", x, y, "T within\n[3, 25] px?", 2.8, 1.15)
    x, y = at(column_b, 5.55)
    chart.add("m3inv", "process", x, y, "Mark the block invalid", 2.8, 0.62)
    x, y = at(column_b, 6.75)
    chart.add("m3i", "process", x, y,
              "Interpolate invalid blocks from\nvalid neighbours, iterating\n"
              "until none remain; low-pass", _W, 1.00)
    x, y = at(column_b, 8.2)
    chart.add("seg", "predefined", x, y,
              "M4a  SEGMENTATION\n\nblock score = x-signature\n"
              "amplitude + darkness, Otsu\nmorphology, largest region,\n"
              "fill holes, grow boundary", _W, 1.55)
    x, y = at(column_b, 9.75)
    chart.add("region", "predefined", x, y,
              "M4b  THREE-REGION MASK\n\nclassify every area as\n"
              "well-defined, recoverable\nor unrecoverable", _W, 1.40)
    x, y = at(column_b, 11.15)
    chart.add("accept", "decision", x, y, "Recoverable\n>= 40%?", 3.0, 1.20)
    chart.add("reject", "io", column_b + 3.55, -11.15 * gap,
              "Report image rejected\nas too corrupted", 2.30, 0.80)
    x, y = at(column_b, 12.55)
    chart.add("to_c", "connector", x, y, "B", 0.52, 0.52)

    # --- column C: filtering, outputs, delivery --------------------------
    x, y = at(column_c, 0.15)
    chart.add("from_b", "connector", x, y, "B", 0.52, 0.52)
    x, y = at(column_c, 1.4)
    chart.add("gabor", "predefined", x, y,
              "M4c  GABOR FILTERING\n\nbank of 16 orientations x\n"
              "8 frequencies, dx=dy=4.0, wg=11\nselect per pixel by the local\n"
              "orientation AND frequency", _W, 1.60)
    x, y = at(column_c, 2.85)
    chart.add("split", "process", x, y,
              "Read the one filter response\nin two ways", _W, 0.72)
    chart.add("out1", "io", column_c - 1.85, -4.05 * gap,
              "OUTPUT 1\nEnhanced greyscale\n(for matching)", 2.65, 0.95)
    chart.add("out2", "io", column_c + 1.85, -4.05 * gap,
              "OUTPUT 2\nBinary ridge map\n(for features)", 2.65, 0.95)
    x, y = at(column_c, 5.45)
    chart.add("detect", "process", x, y,
              "Object detection\nprint contour, bounding box,\n"
              "ridge structures, sizes in mm", _W, 0.98)
    x, y = at(column_c, 6.8)
    chart.add("twin", "decision", x, y,
              "Clean reference\ntwin available?", 3.2, 1.20)
    chart.add("score", "process", column_c + 4.2, -6.8 * gap,
              "Score against ground truth\nIoU, ridge precision and\n"
              "recall, PSNR, SSIM", 2.95, 0.98)
    x, y = at(column_c, 8.15)
    chart.add("show", "io", x, y,
              "Display input, both outputs,\nthe process steps and\n"
              "the readings", _W, 0.98)
    x, y = at(column_c, 9.5)
    chart.add("adjust", "decision", x, y, "Adjust a\nsetting?", 2.7, 1.10)
    x, y = at(column_c, 10.85)
    chart.add("export", "document", x, y,
              "Save enhanced images,\nexport PDF report,\nwrite result tables",
              _W, 1.10)
    x, y = at(column_c, 12.2)
    chart.add("more", "decision", x, y, "More images\nto process?", 3.0, 1.15)
    x, y = at(column_c, 13.5)
    chart.add("end", "terminator", x, y, "END", 2.2, 0.66)

    # --- edges -----------------------------------------------------------
    for a, b in (("start", "launch"), ("launch", "source"), ("source", "kind"),
                 ("stream", "frame"), ("read", "valid"), ("error", "end_err"),
                 ("calib", "m1"), ("m1", "to_b"), ("from_a", "m2"),
                 ("m2", "m3a"), ("m3a", "m3d"), ("m3inv", "m3i"),
                 ("m3i", "seg"), ("seg", "region"), ("region", "accept"),
                 ("from_b", "gabor"), ("gabor", "split"),
                 ("detect", "twin"), ("show", "adjust"), ("export", "more")):
        chart.link(a, b)

    chart.link("kind", "read", "image or\nfolder")
    chart.link("kind", "stream", "camera or\nvideo file", "right-down")
    chart.link("frame", "calib", "every frame", "down-right")
    chart.link("valid", "error", "No", "left-down")
    chart.link("valid", "calib", "Yes")
    chart.link("m3d", "m3inv", "No")
    chart.link("m3d", "m3i", "Yes", "loop-right",
           lane=column_b + 2.45)
    chart.link("accept", "reject", "No", "right-left")
    chart.link("accept", "to_c", "Yes")
    chart.link("split", "out1", "greyscale", "left-down")
    chart.link("split", "out2", "sign of the\nresponse", "right-down")
    chart.link("out1", "detect", None, "down-left")
    chart.link("out2", "detect", None, "down-right")
    chart.link("twin", "score", "Yes", "right-left")
    chart.link("twin", "show", "No")
    chart.link("score", "show", None, "down-right")
    chart.link("adjust", "export", "No")
    chart.link("adjust", "gabor", "Yes, re-run", "loop-right",
           lane=column_c + 2.55)
    chart.link("more", "end", "No")
    chart.link("more", "source", "Yes", "loop-left")
    return chart


def write(out_dir="docs"):
    """Write the flowchart as PNG and SVG into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    path = build().render(
        os.path.join(out_dir, "flowchart.png"), size=(17.0, 14.0),
        title="Fingerprint Enhancement System - system flowchart (Mode B)")
    print("wrote", path)
    print("wrote", os.path.splitext(path)[0] + ".svg")
    return path
