# Reporting - system flowchart for the methodology section.
"""Draws the system flowchart, and a sub-flowchart for each member module.

    python run.py flowchart --out docs

Symbols follow the usual ANSI/ISO convention, and a key is drawn beneath each
diagram:

    terminator          stadium          start and end points
    process             rectangle        one operation
    predefined process  rectangle with   a self-contained algorithm defined
                        side bars        elsewhere
    decision            diamond          a branch, with labelled arrows out
    input / output      parallelogram    data entering or leaving the system
    document            wavy-based box   a file the system produces
    connector           circle           continues at the matching circle

How the detail is divided
-------------------------
The four member-owned modules are complex algorithms that run start to finish
on their own, so in the system chart each is a single PREDEFINED PROCESS
block. That is what the symbol means: the operation is defined elsewhere, and
the reader is not asked to follow its internals in order to follow the system.
Opening them up in the system chart would bury the flow that actually branches
- input handling, validation, the quality verdict, the two outputs, the loops -
under three dozen steps that never branch at all.

Each module then gets its own small sub-flowchart, which is where the internals
are shown. That is the conventional companion to a predefined process, and it
lets the methodology chapter introduce the system first and each algorithm
after.

Every block names one action in a few words. Parameter values are deliberately
not written into the boxes; they belong in the methodology text beside the
reasoning that justifies them.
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
_FILL = {
    "terminator": "#E5E7EB",
    "process": "#FFFFFF",
    "predefined": "#DBEAFE",
    "decision": "#FEF3C7",
    "io": "#DCFCE7",
    "document": "#F5D0FE",
    "connector": "#E5E7EB",
}

_W = 3.15            # default block width
_H = 0.72            # default block height
_FONT = 7.2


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
    _label(axes, x, y, text, 7.8)


def _process(axes, x, y, w, h, text):
    axes.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                             facecolor=_FILL["process"], edgecolor=_EDGE,
                             linewidth=1.0, zorder=3))
    _label(axes, x, y, text)


def _predefined(axes, x, y, w, h, text):
    axes.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                             facecolor=_FILL["predefined"], edgecolor=_EDGE,
                             linewidth=1.1, zorder=3))
    for side in (-1, 1):
        axes.plot([x + side * (w / 2 - 0.17)] * 2, [y - h / 2, y + h / 2],
                  color=_EDGE, linewidth=1.1, zorder=4)
    _label(axes, x, y, text, 7.4)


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
    _label(axes, x, y, text, 7.8)


_DRAW = {"terminator": _terminator, "process": _process,
         "predefined": _predefined, "decision": _decision, "io": _io,
         "document": _document, "connector": _connector}

_LEGEND_ALL = [("terminator", "start / end"), ("process", "process"),
               ("predefined", "predefined process (module)"),
               ("decision", "decision"), ("io", "input / output"),
               ("document", "file produced"), ("connector", "connector")]
_LEGEND_MODULE = [("terminator", "start / end"), ("process", "process"),
                  ("decision", "decision"), ("io", "input / output")]



# ------------------------------------------------------------ the diagram ---

class Chart:
    """Collects blocks and arrows, then renders them."""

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

    def _arrow(self, axes, a, b, label, style, bounds, lane):
        if style == "fork":
            # Down, across, then down again, so one block can feed two
            # side by side without the pair appearing to point at each other.
            start, end = self._port(a, "bottom"), self._port(b, "top")
            middle = (start[1] + end[1]) / 2.0
            axes.add_patch(FancyArrowPatch(
                path=Path([start, (start[0], middle), (end[0], middle), end],
                          [Path.MOVETO, Path.LINETO, Path.LINETO,
                           Path.LINETO]),
                arrowstyle="-|>", mutation_scale=9, linewidth=0.95,
                color=_EDGE, shrinkA=0, shrinkB=1.5, zorder=2))
        elif style in ("loop-left", "loop-right", "loop-across"):
            out_side = "right" if style == "loop-right" else "left"
            in_side = "right" if style == "loop-across" else out_side
            start, end = self._port(a, out_side), self._port(b, in_side)
            if lane is None:
                lane = bounds[1] if out_side == "right" else bounds[0]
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
                "left-right": ("left", "right", "arc3,rad=0"),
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
        axes.text(lx, ly, label, fontsize=6.8, color=_TEXT, ha=ha,
                  va="center", weight="bold", zorder=4)

    def render(self, out_path, size, title, legend=None, subtitle=None):
        figure, axes = plt.subplots(figsize=size)
        axes.set_axis_off()

        xs, ys = [], []
        for _kind, x, y, w, h, _text in self.nodes.values():
            xs += [x - w / 2, x + w / 2]
            ys += [y - h / 2, y + h / 2]
        left, right = min(xs) - 1.7, max(xs) + 1.6
        bottom, top = min(ys) - 1.4, max(ys) + (1.5 if subtitle else 1.2)
        lanes = (left + 0.55, right - 0.50)

        for _key, (kind, x, y, w, h, text) in self.nodes.items():
            _DRAW[kind](axes, x, y, w, h, text)
        for a, b, label, style, lane in self.edges:
            self._arrow(axes, a, b, label, style, lanes, lane)

        axes.set_xlim(left, right)
        axes.set_ylim(bottom, top)
        centre = (left + right) / 2
        axes.text(centre, top - 0.35, title, ha="center", va="center",
                  fontsize=13, weight="bold", color=_TEXT)
        if subtitle:
            axes.text(centre, top - 0.78, subtitle, ha="center", va="center",
                      fontsize=8.5, color="#475569")
        # Only key the symbols this diagram actually contains.
        used = {kind for kind, *_rest in self.nodes.values()}
        items = [item for item in (legend or _LEGEND_ALL) if item[0] in used]
        self._legend(axes, left + 0.9, bottom + 0.5, items)

        figure.tight_layout()
        figure.savefig(out_path, dpi=200, bbox_inches="tight",
                       facecolor="white")
        figure.savefig(os.path.splitext(out_path)[0] + ".svg",
                       bbox_inches="tight", facecolor="white")
        plt.close(figure)
        return out_path

    def _legend(self, axes, x, y, items):
        cursor = x
        for kind, caption in items:
            _DRAW[kind](axes, cursor, y, 0.95, 0.32, "")
            axes.text(cursor + 0.60, y, caption, fontsize=6.8, va="center",
                      ha="left", color=_TEXT)
            cursor += 0.95 + 0.28 + len(caption) * 0.105


# ------------------------------------------------------- the system chart ---

def build():
    """The system flow. Each module is one predefined-process block."""
    chart = Chart()
    a, b = 0.0, 7.4
    gap = 1.24

    def at(column, index):
        return column, -index * gap

    # --- column A: input, validation, then modules 1 to 3 ----------------
    chart.add("start", "terminator", *at(a, 0), "START", 2.1, 0.64)
    chart.add("launch", "process", *at(a, 1), "Launch application")
    chart.add("source", "io", *at(a, 2), "Select input source")
    chart.add("kind", "decision", *at(a, 3.2), "Input\ntype?", 2.5, 1.02)
    chart.add("read", "io", *at(a, 4.4), "Read image file")
    chart.add("valid", "decision", *at(a, 5.6), "Valid\nimage?", 2.5, 1.02)
    chart.add("calib", "process", *at(a, 6.8), "Calibrate image scale")
    chart.add("m1", "predefined", *at(a, 8.0), "M1  Preprocessing", _W, 0.86)
    chart.add("m2", "predefined", *at(a, 9.2), "M2  Orientation field",
              _W, 0.86)
    chart.add("m3", "predefined", *at(a, 10.4), "M3  Ridge frequency",
              _W, 0.86)
    chart.add("to_b", "connector", *at(a, 11.5), "A", 0.50, 0.50)

    # The batch side of the input decision. A decision symbol must have at
    # least two labelled exits; previously this diamond had none at all and
    # the arrow ran from "Select input source" straight through it.
    chart.add("list", "process", a + 3.85, -3.2 * gap,
              "List the images in the folder", 2.75)

    chart.add("error", "io", a - 4.1, -5.6 * gap, "Show error message", 2.5)

    # --- column B: module 4, outputs, delivery ---------------------------
    chart.add("from_a", "connector", *at(b, 0.15), "A", 0.50, 0.50)
    chart.add("m4a", "predefined", *at(b, 1.35),
              "M4a  Region mask", _W, 0.86)
    chart.add("accept", "process", *at(b, 2.6),
              "Record retention status", 2.9, 0.80)
    chart.add("m4b", "predefined", *at(b, 3.85),
              "M4b  Gabor filtering", _W, 0.86)
    chart.add("out1", "io", b - 1.80, -5.05 * gap, "Enhanced greyscale", 2.6)
    chart.add("out2", "io", b + 1.80, -5.05 * gap, "Binary ridge map", 2.6)
    chart.add("detect", "process", *at(b, 6.25),
              "Collect both outputs")
    # Evaluation is no-reference: both steps read the capture itself. There is
    # no ground-truth branch, because an FVC capture has no clean counterpart.
    chart.add("quality", "predefined", *at(b, 7.45),
              "Measure quality before and after")
    chart.add("verify", "predefined", *at(b, 8.65),
              "Measure evidence overlap")
    chart.add("show", "io", *at(b, 9.85), "Display results and readings")
    chart.add("adjust", "decision", *at(b, 11.1), "Adjust a\nsetting?",
              2.6, 1.05)
    chart.add("export", "decision", *at(b, 12.35), "Export\nrequested?", 2.6, 1.05)
    chart.add("save", "predefined", b + 4.1, -12.35 * gap,
              "Prepare requested export", 2.9, 0.8)
    chart.add("saved", "io", b + 4.1, -13.6 * gap,
              "Write images or PDF", 2.9, 0.8)
    chart.add("more", "decision", *at(b, 13.6), "Select another\nimage?", 2.6, 1.05)
    chart.add("close", "decision", *at(b, 14.9), "Close\napplication?", 2.6, 1.05)
    chart.add("end", "terminator", *at(b, 16.1), "END", 2.1, 0.64)

    for pair in (("start", "launch"), ("launch", "source"),
                 ("source", "kind"), ("read", "valid"),
                 ("calib", "m1"), ("m1", "m2"),
                 ("m2", "m3"), ("m3", "to_b"), ("from_a", "m4a"),
                 ("m4a", "accept"), ("detect", "quality"),
                 ("quality", "verify"), ("verify", "show"),
                 ("show", "adjust")):
        chart.link(*pair)

    # Both exits of the input decision, and both exits of the validity check.
    chart.link("kind", "read", "Single image")
    chart.link("kind", "list", "Folder", "right-left")
    # The return lane has to clear the list block on its left and the M4b
    # block, whose left edge sits at b - _W / 2 = 5.83, on its right.
    chart.link("list", "read", None, "loop-right", lane=a + 5.55)
    chart.link("valid", "error", "No", "left-down")
    chart.link("error", "source", None, "loop-left")
    chart.link("valid", "calib", "Yes")
    # The implementation records status but does not gate Gabor filtering.
    chart.link("accept", "m4b")
    chart.link("m4b", "out1", None, "fork")
    chart.link("m4b", "out2", None, "fork")
    chart.link("out1", "detect", None, "down-left")
    chart.link("out2", "detect", None, "down-right")
    chart.link("adjust", "export", "No")
    chart.link("export", "more", "No")
    chart.link("export", "save", "Yes", "right-left")
    chart.link("save", "saved")
    chart.link("saved", "more", None, "left-right")
    # Changing a setting re-runs the whole pipeline, not only the filtering.
    chart.link("adjust", "m1", "Yes", "loop-across", lane=b - 2.85)
    chart.link("more", "close", "No")
    chart.link("close", "end", "Yes")
    chart.link("close", "adjust", "No", "loop-right")
    chart.link("more", "source", "Yes", "loop-left")
    return chart


# ---------------------------------------------------- the module charts ---

# One entry per module. ``steps`` is the straight-through sequence; a decision
# is written as ("decision", question). ``branch`` sends the No side through
# an extra block that rejoins the sequence, and ``loop`` sends the Yes side
# back to an earlier step, which is how the iterative parts are drawn.
_MODULES = {
    "m1": {
        "title": "M1  Preprocessing",
        "subtitle": "reduces noise before ridge analysis",
        "steps": [
            ("process", "Detect the dead border"),
            ("process", "Fill it with background"),
            ("process", "Detect impulse pixels"),
            ("process", "Replace only those pixels"),
            ("decision", "Impulses remain\nand passes left?"),
            ("process", "Estimate the noise level"),
            ("process", "Remove residual noise"),
            ("process", "Stretch the contrast"),
            ("process", "Normalise mean and variance"),
        ],
        "straight_labels": {4: "No"},
        "loops": [(4, 2, "Yes")],
        "branches": [],
    },
    "m2": {
        "title": "M2  Orientation field",
        "subtitle": "the direction the ridges run, block by block",
        "steps": [
            ("process", "Compute pixel gradients"),
            ("process", "Accumulate over each block"),
            ("process", "Convert to the doubled angle"),
            ("process", "Low-pass the block field"),
            ("process", "Recover ridge orientation"),
            ("process", "Resample to the pixel grid"),
        ],
        "straight_labels": {},
        "loops": [],
        "branches": [],
    },
    "m3": {
        "title": "M3  Ridge frequency",
        "subtitle": "how far apart the ridges are, block by block",
        "steps": [
            ("process", "Take an oriented window"),
            ("process", "Average along the ridges"),
            ("process", "Find the signal peaks"),
            ("process", "Measure the mean spacing"),
            ("decision", "Spacing\nvalid?"),
            ("process", "Fill from valid neighbours"),
            ("decision", "Any block\nstill invalid?"),
            ("process", "Smooth the frequency image"),
        ],
        "straight_labels": {4: "Yes", 6: "No"},
        "loops": [(6, 5, "Yes")],
        "branches": [(4, "No", "Mark the block invalid", 5)],
    },
    "m4": {
        "title": "M4  Region mask and Gabor filtering",
        "subtitle": "decides where filtering is justified, then filters",
        # In the order the code performs them: the largest region is selected
        # before the holes are filled, not after, and the boundary is grown
        # and smoothed last.
        "steps": [
            ("process", "Score each block"),
            ("process", "Threshold the scores"),
            ("process", "Remove specks, bridge gaps"),
            ("process", "Keep the largest region"),
            ("process", "Fill the encircled holes"),
            ("process", "Grow and smooth the boundary"),
            ("process", "Classify the three regions"),
            ("process", "Build the filter bank"),
            ("process", "Choose a filter per pixel"),
            ("process", "Convolve the image"),
            ("process", "Read the response two ways"),
        ],
        "straight_labels": {},
        "loops": [],
        "branches": [],
    },
}


def build_module(key):
    """A sub-flowchart showing the internals of one module."""
    spec = _MODULES[key]
    chart = Chart()
    gap = 1.16

    chart.add("start", "terminator", 0.0, 0.0, "START", 2.0, 0.62)
    for index, (kind, text) in enumerate(spec["steps"]):
        if kind == "decision":
            chart.add(f"s{index}", "decision", 0.0, -(index + 1) * gap, text,
                      2.7, 1.08)
        else:
            chart.add(f"s{index}", "process", 0.0, -(index + 1) * gap, text)
    last = len(spec["steps"])
    chart.add("end", "terminator", 0.0, -(last + 1) * gap, "END", 2.0, 0.62)

    # the straight-through sequence
    names = ["start"] + [f"s{i}" for i in range(last)] + ["end"]
    for position in range(len(names) - 1):
        label = spec["straight_labels"].get(position - 1)
        chart.link(names[position], names[position + 1], label)

    # a No side that does extra work before rejoining
    for source, label, text, rejoin in spec["branches"]:
        side = f"b{source}"
        chart.add(side, "process", 4.0, -(source + 1) * gap, text, 2.9)
        chart.link(f"s{source}", side, label, "right-left")
        chart.link(side, f"s{rejoin}", None, "loop-right", lane=6.05)

    # a Yes side that goes back to an earlier step
    for source, target, label in spec["loops"]:
        chart.link(f"s{source}", f"s{target}", label, "loop-right", lane=2.35)

    return chart, spec["title"], spec["subtitle"]


def write(out_dir="docs"):
    """Write the system flowchart and the four module sub-flowcharts."""
    os.makedirs(out_dir, exist_ok=True)
    written = []

    written.append(build().render(
        os.path.join(out_dir, "flowchart.png"), size=(14.5, 13.0),
        title="Fingerprint Enhancement System - system flowchart (Mode B)",
        subtitle="each member module is a predefined process; its internals "
                 "are shown in its own sub-flowchart"))

    for key in _MODULES:
        chart, title, subtitle = build_module(key)
        written.append(chart.render(
            os.path.join(out_dir, f"flowchart_{key}.png"), size=(8.0, 12.5),
            title=title, subtitle=subtitle, legend=_LEGEND_MODULE))

    for path in written:
        print("wrote", path, "and", os.path.basename(
            os.path.splitext(path)[0] + ".svg"))
    return written[0]
