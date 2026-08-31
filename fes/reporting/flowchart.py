# Reporting - system flowchart for the methodology section.
"""Draws the system flowchart using standard flowchart symbols.

    python run.py flowchart --out docs

Symbols follow the usual ANSI/ISO convention, and a key is drawn beneath the
diagram:

    terminator      stadium         start and end points
    process         rectangle       one operation
    decision        diamond         a branch, with labelled arrows out
    input / output  parallelogram   data entering or leaving the system
    document        wavy-based box  a file the system produces
    connector       circle          continues at the matching circle

Two conventions keep it readable. Each block names ONE action in a few words,
because a block a reader has to stop and study defeats the purpose of a
flowchart; the detail lives in the number of blocks, not in the text inside
them. The parameter values are deliberately not written into the boxes - they
belong in the methodology text, next to the reasoning that justifies them.

The four member-owned modules are shown as labelled bands behind the blocks
they contain, so the module structure is visible without any block having to
carry a module name.

Generating the diagram rather than drawing it by hand keeps it honest: the
steps and branches drawn here are the ones the code performs.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import (Circle, FancyArrowPatch,          # noqa: E402
                                FancyBboxPatch, PathPatch, Polygon,
                                Rectangle)
from matplotlib.path import Path                                  # noqa: E402

_EDGE = "#1F2937"
_TEXT = "#111827"
_BAND_EDGE = "#94A3B8"
_FILL = {
    "terminator": "#E5E7EB",
    "process": "#FFFFFF",
    "decision": "#FEF3C7",
    "io": "#DCFCE7",
    "document": "#F5D0FE",
    "connector": "#E5E7EB",
}
_BAND_FILL = {"M1": "#EFF6FF", "M2": "#F0FDF4", "M3": "#FEFCE8",
              "M4": "#FDF2F8"}

_W = 3.05            # default block width
_H = 0.70            # default block height
_FONT = 7.0


# ---------------------------------------------------------------- shapes ---

def _label(axes, x, y, text, size=_FONT):
    if text:
        axes.text(x, y, text, ha="center", va="center", fontsize=size,
                  color=_TEXT, linespacing=1.30, zorder=4)


def _terminator(axes, x, y, w, h, text):
    axes.add_patch(FancyBboxPatch(
        (x - w / 2 + h / 2, y - h / 2), w - h, h,
        boxstyle=f"round,pad=0,rounding_size={h / 2}",
        facecolor=_FILL["terminator"], edgecolor=_EDGE, linewidth=1.0,
        zorder=3))
    _label(axes, x, y, text, 7.6)


def _process(axes, x, y, w, h, text):
    axes.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                             facecolor=_FILL["process"], edgecolor=_EDGE,
                             linewidth=1.0, zorder=3))
    _label(axes, x, y, text)


def _decision(axes, x, y, w, h, text):
    axes.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y),
                            (x, y - h / 2), (x - w / 2, y)], closed=True,
                           facecolor=_FILL["decision"], edgecolor=_EDGE,
                           linewidth=1.0, zorder=3))
    _label(axes, x, y, text)


def _io(axes, x, y, w, h, text):
    skew = h * 0.42
    axes.add_patch(Polygon([(x - w / 2 + skew, y + h / 2),
                            (x + w / 2, y + h / 2),
                            (x + w / 2 - skew, y - h / 2),
                            (x - w / 2, y - h / 2)], closed=True,
                           facecolor=_FILL["io"], edgecolor=_EDGE,
                           linewidth=1.0, zorder=3))
    _label(axes, x, y, text)


def _document(axes, x, y, w, h, text):
    left, right = x - w / 2, x + w / 2
    top, bottom = y + h / 2, y - h / 2
    wave = h * 0.18
    path = Path([(left, top), (right, top), (right, bottom),
                 (x + w * 0.25, bottom - 2 * wave),
                 (x - w * 0.25, bottom + 2 * wave),
                 (left, bottom), (left, top)],
                [Path.MOVETO, Path.LINETO, Path.LINETO,
                 Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY])
    axes.add_patch(PathPatch(path, facecolor=_FILL["document"],
                             edgecolor=_EDGE, linewidth=1.0, zorder=3))
    _label(axes, x, y + wave, text)


def _connector(axes, x, y, w, h, text):
    axes.add_patch(Circle((x, y), max(w, h) / 2,
                          facecolor=_FILL["connector"], edgecolor=_EDGE,
                          linewidth=1.0, zorder=3))
    _label(axes, x, y, text, 7.6)


_DRAW = {"terminator": _terminator, "process": _process,
         "decision": _decision, "io": _io, "document": _document,
         "connector": _connector}


# ------------------------------------------------------------ the diagram ---

class Chart:
    """Collects blocks, module bands and arrows, then renders them."""

    def __init__(self):
        self.nodes = {}
        self.edges = []
        self.bands = []

    def add(self, key, kind, x, y, text, w=_W, h=_H):
        self.nodes[key] = (kind, x, y, w, h, text)
        return key

    def band(self, key, title, members, pad=0.42):
        self.bands.append((key, title, members, pad))

    def link(self, a, b, label=None, style="straight", lane=None):
        """``lane`` is the x a loop route runs along; the chart edge if None."""
        self.edges.append((a, b, label, style, lane))

    def _port(self, key, side):
        _kind, x, y, w, h, _text = self.nodes[key]
        return {"top": (x, y + h / 2), "bottom": (x, y - h / 2),
                "left": (x - w / 2, y), "right": (x + w / 2, y)}[side]

    def _draw_bands(self, axes):
        for key, title, members, pad in self.bands:
            xs, ys = [], []
            for name in members:
                _kind, x, y, w, h, _text = self.nodes[name]
                xs += [x - w / 2, x + w / 2]
                ys += [y - h / 2, y + h / 2]
            left, right = min(xs) - pad, max(xs) + pad
            bottom, top = min(ys) - pad, max(ys) + pad
            axes.add_patch(FancyBboxPatch(
                (left, bottom), right - left, top - bottom,
                boxstyle="round,pad=0,rounding_size=0.18",
                facecolor=_BAND_FILL.get(key, "#F8FAFC"),
                edgecolor=_BAND_EDGE, linewidth=1.0, linestyle=(0, (5, 3)),
                zorder=1))
            # The title sits horizontally just above the band. Running it up
            # the side forced it to shrink to fit the height, which left the
            # shorter bands illegible.
            # A white backing keeps the dashed band edges from running
            # through the title where two bands sit close together.
            axes.text(left + 0.05, top + 0.20, title, ha="left", va="center",
                      fontsize=8.0, weight="bold", color="#475569", zorder=5,
                      bbox=dict(facecolor="white", edgecolor="none",
                                boxstyle="square,pad=0.22"))

    def _arrow(self, axes, a, b, label, style, bounds, lane):
        if style in ("loop-left", "loop-right"):
            side = "left" if style == "loop-left" else "right"
            start, end = self._port(a, side), self._port(b, side)
            if lane is None:
                lane = bounds[0] if side == "left" else bounds[1]
            axes.add_patch(FancyArrowPatch(
                path=Path([start, (lane, start[1]), (lane, end[1]), end],
                          [Path.MOVETO, Path.LINETO, Path.LINETO,
                           Path.LINETO]),
                arrowstyle="-|>", mutation_scale=9, linewidth=0.95,
                color=_EDGE, shrinkA=0, shrinkB=1.5, zorder=2))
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
            start, end = self._port(a, ports[0]), self._port(b, ports[1])
            axes.add_patch(FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=9,
                linewidth=0.95, color=_EDGE, connectionstyle=ports[2],
                shrinkA=0, shrinkB=1.5, zorder=2))

        if not label:
            return
        if style == "straight":
            lx, ly, ha = start[0] + 0.09, (start[1] + end[1]) / 2, "left"
        elif style == "right-left":
            lx, ly, ha = (start[0] + end[0]) / 2, start[1] + 0.15, "center"
        elif style in ("down-right", "down-left"):
            lx, ly, ha = start[0] + 0.11, start[1] - 0.20, "left"
        elif style in ("right-down", "loop-right"):
            lx, ly, ha = start[0] + 0.13, start[1] + 0.16, "left"
        else:
            lx, ly, ha = start[0] - 0.13, start[1] + 0.16, "right"
        axes.text(lx, ly, label, fontsize=6.6, color=_TEXT, ha=ha,
                  va="center", weight="bold", zorder=4)

    def render(self, out_path, size, title):
        figure, axes = plt.subplots(figsize=size)
        axes.set_axis_off()

        xs, ys = [], []
        for _kind, x, y, w, h, _text in self.nodes.values():
            xs += [x - w / 2, x + w / 2]
            ys += [y - h / 2, y + h / 2]
        left, right = min(xs) - 1.7, max(xs) + 1.6
        bottom, top = min(ys) - 1.5, max(ys) + 1.4
        lanes = (left + 0.55, right - 0.50)

        self._draw_bands(axes)
        for _key, (kind, x, y, w, h, text) in self.nodes.items():
            _DRAW[kind](axes, x, y, w, h, text)
        for a, b, label, style, lane in self.edges:
            self._arrow(axes, a, b, label, style, lanes, lane)

        axes.set_xlim(left, right)
        axes.set_ylim(bottom, top)
        axes.text((left + right) / 2, top - 0.4, title, ha="center",
                  va="center", fontsize=13, weight="bold", color=_TEXT)
        self._legend(axes, left + 0.9, bottom + 0.55)

        figure.tight_layout()
        figure.savefig(out_path, dpi=200, bbox_inches="tight",
                       facecolor="white")
        figure.savefig(os.path.splitext(out_path)[0] + ".svg",
                       bbox_inches="tight", facecolor="white")
        plt.close(figure)
        return out_path

    def _legend(self, axes, x, y):
        items = [("terminator", "start / end"), ("process", "process"),
                 ("decision", "decision"), ("io", "input / output"),
                 ("document", "file produced"), ("connector", "connector")]
        cursor = x
        for kind, caption in items:
            _DRAW[kind](axes, cursor, y, 0.95, 0.32, "")
            axes.text(cursor + 0.60, y, caption, fontsize=6.8, va="center",
                      ha="left", color=_TEXT)
            cursor += 0.95 + 0.28 + len(caption) * 0.105


# ------------------------------------------------------------------ build ---

def build():
    """The whole system flow, one action per block."""
    chart = Chart()
    a, b, c = 0.0, 6.5, 13.0          # column centres
    gap = 1.06

    def at(column, index):
        return column, -index * gap

    # --- column A: input, validation, M1 ---------------------------------
    chart.add("start", "terminator", *at(a, 0), "START", 2.1, 0.62)
    chart.add("launch", "process", *at(a, 1), "Launch application")
    chart.add("source", "io", *at(a, 2), "Select input source")
    chart.add("kind", "decision", *at(a, 3.15), "Input\ntype?", 2.5, 1.00)
    chart.add("read", "io", *at(a, 4.35), "Read image file")
    chart.add("valid", "decision", *at(a, 5.5), "Valid\nimage?", 2.5, 1.00)
    chart.add("calib", "process", *at(a, 6.7), "Calibrate image scale")

    chart.add("stream", "process", a + 3.15, -3.15 * gap,
              "Open video stream", 2.2)
    chart.add("frame", "io", a + 3.15, -4.35 * gap, "Capture next frame", 2.2)
    chart.add("error", "io", a - 4.0, -5.5 * gap, "Show error message", 2.4)
    chart.add("end_err", "terminator", a - 4.0, -6.7 * gap, "END", 2.0, 0.62)

    chart.add("m1a", "process", *at(a, 8.2), "Detect rotation padding")
    chart.add("m1b", "process", *at(a, 9.2), "Detect impulse pixels")
    chart.add("m1c", "process", *at(a, 10.2), "Repair those pixels only")
    chart.add("m1d", "process", *at(a, 11.2), "Remove residual noise")
    chart.add("m1e", "process", *at(a, 12.2), "Stretch contrast")
    chart.add("m1f", "process", *at(a, 13.2), "Normalise mean and variance")
    chart.add("to_b", "connector", *at(a, 14.3), "A", 0.50, 0.50)
    chart.band("M1", "M1  PREPROCESSING",
               ["m1a", "m1b", "m1c", "m1d", "m1e", "m1f"])

    # --- column B: M2 and M3 ---------------------------------------------
    chart.add("from_a", "connector", *at(b, 0.15), "A", 0.50, 0.50)
    chart.add("m2a", "process", *at(b, 1.6), "Compute image gradients")
    chart.add("m2b", "process", *at(b, 2.6), "Estimate block orientation")
    chart.add("m2c", "process", *at(b, 3.6), "Smooth orientation field")
    chart.band("M2", "M2  ORIENTATION", ["m2a", "m2b", "m2c"])

    chart.add("m3a", "process", *at(b, 5.25), "Take oriented window")
    chart.add("m3b", "process", *at(b, 6.25), "Measure ridge spacing")
    chart.add("m3c", "decision", *at(b, 7.5), "Spacing\nvalid?", 2.6, 1.05)
    chart.add("m3d", "process", *at(b, 8.75), "Mark block invalid")
    chart.add("m3e", "process", *at(b, 9.9), "Fill in from neighbours")
    chart.add("m3f", "process", *at(b, 10.9), "Smooth frequency image")
    chart.band("M3", "M3  RIDGE FREQUENCY",
               ["m3a", "m3b", "m3c", "m3d", "m3e", "m3f"])
    chart.add("to_c", "connector", *at(b, 12.0), "B", 0.50, 0.50)

    # --- column C: M4, outputs, delivery ---------------------------------
    chart.add("from_b", "connector", *at(c, 0.15), "B", 0.50, 0.50)
    chart.add("m4a", "process", *at(c, 1.6), "Score and threshold blocks")
    chart.add("m4b", "process", *at(c, 2.6), "Clean and fill the mask")
    chart.add("m4c", "process", *at(c, 3.6), "Classify the three regions")
    chart.add("accept", "decision", *at(c, 4.85),
              "Enough\nrecoverable?", 2.9, 1.10)
    chart.add("m4d", "process", *at(c, 6.1), "Apply Gabor filter bank")
    chart.band("M4", "M4  REGION MASK AND FILTERING",
               ["m4a", "m4b", "m4c", "accept", "m4d"])

    chart.add("reject", "io", c + 4.0, -4.85 * gap, "Report image rejected",
              2.6)
    chart.add("out1", "io", c - 1.75, -7.30 * gap,
              "Enhanced greyscale", 2.55)
    chart.add("out2", "io", c + 1.75, -7.30 * gap,
              "Binary ridge map", 2.55)
    chart.add("detect", "process", *at(c, 8.45), "Detect contour and ridges")
    chart.add("twin", "decision", *at(c, 9.7),
              "Reference\ntwin found?", 2.9, 1.10)
    chart.add("score", "process", c + 4.0, -9.70 * gap,
              "Score against ground truth", 2.9)
    chart.add("show", "io", *at(c, 10.95), "Display results and readings")
    chart.add("adjust", "decision", *at(c, 12.2),
              "Adjust a\nsetting?", 2.6, 1.05)
    chart.add("export", "document", *at(c, 13.45), "Save images and report",
              _W, 0.86)
    chart.add("more", "decision", *at(c, 14.7),
              "More\nimages?", 2.6, 1.05)
    chart.add("end", "terminator", *at(c, 15.85), "END", 2.1, 0.62)

    # --- arrows -----------------------------------------------------------
    for pair in (("start", "launch"), ("launch", "source"),
                 ("source", "kind"), ("stream", "frame"), ("read", "valid"),
                 ("error", "end_err"), ("calib", "m1a"), ("m1a", "m1b"),
                 ("m1b", "m1c"), ("m1c", "m1d"), ("m1d", "m1e"),
                 ("m1e", "m1f"), ("m1f", "to_b"), ("from_a", "m2a"),
                 ("m2a", "m2b"), ("m2b", "m2c"), ("m2c", "m3a"),
                 ("m3a", "m3b"), ("m3b", "m3c"), ("m3d", "m3e"),
                 ("m3e", "m3f"), ("m3f", "to_c"), ("from_b", "m4a"),
                 ("m4a", "m4b"), ("m4b", "m4c"), ("m4c", "accept"),
                 ("detect", "twin"), ("show", "adjust"), ("export", "more")):
        chart.link(*pair)

    chart.link("kind", "read", "image")
    chart.link("kind", "stream", "video", "right-down")
    chart.link("frame", "calib", "each frame", "down-left")
    chart.link("valid", "error", "No", "left-down")
    chart.link("valid", "calib", "Yes")
    chart.link("m3c", "m3d", "No")
    chart.link("m3c", "m3e", "Yes", "loop-right", lane=b + 2.35)
    chart.link("accept", "reject", "No", "right-left")
    chart.link("accept", "m4d", "Yes")
    chart.link("m4d", "out1", None, "down-right")
    chart.link("m4d", "out2", None, "down-left")
    chart.link("out1", "detect", None, "down-left")
    chart.link("out2", "detect", None, "down-right")
    chart.link("twin", "score", "Yes", "right-left")
    chart.link("twin", "show", "No")
    chart.link("score", "show", None, "down-right")
    chart.link("adjust", "export", "No")
    chart.link("adjust", "m4d", "Yes", "loop-right", lane=c + 2.45)
    chart.link("more", "end", "No")
    chart.link("more", "source", "Yes", "loop-left")
    return chart


def write(out_dir="docs"):
    """Write the flowchart as PNG and SVG into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    path = build().render(
        os.path.join(out_dir, "flowchart.png"), size=(16.0, 13.0),
        title="Fingerprint Enhancement System - system flowchart (Mode B)")
    print("wrote", path)
    print("wrote", os.path.splitext(path)[0] + ".svg")
    return path
