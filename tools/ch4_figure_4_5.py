"""Figure 4.5: the unrecoverable threshold swept from 0 to 15.

Drawn from allimages_threshold.csv, which holds one real run per image per
setting. Each plotted point is the mean of the twelve selected images and the
shaded band is the range across them, so the reader can see both the trend and
how much the images disagree.
"""
import csv
import os
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "outputs")
FIGURES = os.path.join(REPO, "fes", "outputs")
os.makedirs(FIGURES, exist_ok=True)
SRC = os.path.join(OUT, "allimages_threshold.csv")

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2df"
SUPPORT, COVERAGE, DISCARD = "#2a78d6", "#eb6834", "#8a8a86"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.family": "DejaVu Sans",
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})

with open(SRC, encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))

settings = list(OrderedDict.fromkeys(r["setting"] for r in rows))
x = [float(s.split()[0]) for s in settings]


def series(key):
    mean, low, high = [], [], []
    for s in settings:
        values = [float(r[key]) for r in rows if r["setting"] == s]
        mean.append(sum(values) / len(values))
        low.append(min(values))
        high.append(max(values))
    return mean, low, high


support, s_lo, s_hi = series("raw ridge support")
coverage, c_lo, c_hi = series("raw ridge coverage")
discard, d_lo, d_hi = series("raw unrecoverable")

figure, axes = plt.subplots(figsize=(7.4, 4.3))
for values, lo, hi, colour, label in (
        (support, s_lo, s_hi, SUPPORT, "Ridge support"),
        (coverage, c_lo, c_hi, COVERAGE, "Ridge coverage"),
        (discard, d_lo, d_hi, DISCARD, "Print declared unrecoverable")):
    axes.plot(x, values, color=colour, linewidth=2, marker="o",
              markersize=5, label=label, zorder=3)
    axes.fill_between(x, lo, hi, color=colour, alpha=0.12, linewidth=0)

default = 2.5
axes.axvline(default, color=INK2, linewidth=1, linestyle=(0, (4, 3)),
             zorder=1)
axes.annotate("default 2.5", xy=(default, 101), xytext=(default + 0.3, 101),
              color=INK2, fontsize=8, va="top")

axes.set_xlabel("Unrecoverable threshold")
axes.set_ylabel("per cent")
# 2.5 and 3.0 sit half a unit apart on an axis running to 15, so upright
# labels overlap and print as one. Angling them keeps every setting legible
# while the points stay at their true positions on the scale.
axes.set_xticks(x)
axes.set_xticklabels(["%g" % v for v in x], rotation=45, ha="right",
                     fontsize=8.5)
axes.set_ylim(0, 105)
axes.grid(axis="y", color=GRID, linewidth=0.8)
axes.set_axisbelow(True)
axes.legend(frameon=False, loc="center left", fontsize=8.5)
axes.set_title("Effect of the unrecoverable threshold, mean of the twelve "
               "selected images\nshaded band: the range across those twelve",
               fontsize=9.5, color=INK, loc="left", pad=10)

figure.tight_layout()
target = os.path.join(FIGURES, "figure_threshold_tradeoff.png")
figure.savefig(target, dpi=200)
print("wrote", target)
print("\nplotted points, mean of the twelve:")
print("  threshold : " + "  ".join("%5s" % s.split()[0] for s in settings))
print("  support   : " + "  ".join("%5.1f" % v for v in support))
print("  coverage  : " + "  ".join("%5.1f" % v for v in coverage))
print("  discarded : " + "  ".join("%5.1f" % v for v in discard))
cross = [i for i in range(1, len(x))
         if (support[i] - coverage[i]) * (support[i - 1] - coverage[i - 1]) < 0]
print("\nsupport and coverage cross between settings:",
      "none, support is above coverage throughout" if not cross
      else ", ".join("%s and %s" % (x[i - 1], x[i]) for i in cross))
