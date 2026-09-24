"""Table 4.3, generated from the system rather than typed out.

Minimum, maximum, step, default and whether an automatic mode exists are all
read from fes.config, so the table cannot drift from what the interface
actually offers. The automatic denoise strength is resolved per image, so the
range it is held to is reported as well.
"""
import csv
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fes.config import DEFAULT_CONFIG, TUNABLE_CONTROLS
from fes.modules.m1_preprocess import _MAX_STRENGTH, _MIN_STRENGTH

OUT = os.path.join(REPO, "outputs")
os.makedirs(OUT, exist_ok=True)

# Only the denoise strength has an automatic mode; the rest are always the
# number shown on the control.
AUTOMATIC = {
    "denoise_strength":
        "Yes. The noise is measured per image and used as the strength, "
        "held between %g and %g." % (_MIN_STRENGTH, _MAX_STRENGTH),
}

WHAT = {
    "gabor_kernel":
        "Width of the Gabor filter window. Must be odd so it has a centre "
        "pixel, and wide enough for one ridge and its valley, which is why "
        "the minimum is 7 and not 3.",
    "gabor_sigma":
        "Spread of the Gaussian envelope inside that window. Below 2 the "
        "envelope is narrower than one ridge; above 8 it is wider than the "
        "default window and is clipped by it.",
    "block_size":
        "Side of the block over which one orientation and one ridge spacing "
        "are agreed. At 8 a block holds about one ridge period; at 32 the "
        "ridge direction genuinely changes inside one block.",
    "denoise_strength":
        "Strength of the non local means filter. Zero switches the filter "
        "off. The measured noise never exceeds about 15, so larger values "
        "remove ridges rather than noise.",
    "segment_grow":
        "How far the detected print outline is grown outward. Zero leaves "
        "the shortfall at the print edge uncorrected; 16 is one whole block, "
        "beyond which background is admitted.",
    "unrecoverable_amplitude":
        "The x signature amplitude below which an area inside the print is "
        "left blank rather than filtered. Zero disables the rejection; 15 is "
        "above the median amplitude of a healthy print.",
}

rows = []
for attribute, label, low, high, step, is_integer in TUNABLE_CONTROLS:
    default = getattr(DEFAULT_CONFIG.tunables, attribute)
    fmt = (lambda v: "%d" % v) if is_integer else (lambda v: "%g" % v)
    rows.append([
        label,
        fmt(low),
        fmt(high),
        ("%d, odd values only" % step) if attribute == "gabor_kernel"
        else fmt(step),
        "automatic" if default is None else fmt(default),
        AUTOMATIC.get(attribute, "No"),
        WHAT[attribute],
    ])

HEADER = ["Parameter", "Minimum", "Maximum", "Step", "Default",
          "Automatic mode", "What it controls, and why the range ends there"]

path = os.path.join(OUT, "table_4_3_parameters.csv")
with open(path, "w", newline="", encoding="utf-8") as handle:
    csv.writer(handle).writerows([HEADER] + rows)

widths = [max(len(HEADER[i]), max(len(r[i]) for r in rows))
          for i in range(len(HEADER) - 1)]
print(" | ".join(HEADER[i].ljust(widths[i]) for i in range(len(widths))))
print("-|-".join("-" * w for w in widths))
for r in rows:
    print(" | ".join(r[i].ljust(widths[i]) for i in range(len(widths))))
print("\nwrote", os.path.basename(path))
