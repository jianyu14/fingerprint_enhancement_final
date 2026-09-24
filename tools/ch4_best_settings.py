"""Table 4.10: the improved setting found for each of the twelve images.

Every combination is run in full on every image. Nothing is carried over from
the single-parameter sweeps.

SEARCH SPACE
    Gabor kernel size        11, 15, 19
    Gabor envelope width     2.0, 3.0, 4.0
    Boundary growth          2, 4, 8, 12
    Unrecoverable threshold  0.0, 2.5
    Block size               held at 16
    Denoise strength         held at automatic
72 combinations on each of 12 images, 864 runs in total.

Growth 2 is included deliberately. An earlier version of this search left it
out and reported growth 4 or 8 as best everywhere, which was an artefact of
the grid rather than a finding: 2 turns out to be the best value on several
images. Block size and denoise strength are held at their defaults because
Tables 4.6 and 4.7 show neither has a consistent effect across the twelve.
That is a stated limit of this search, not a claim that they cannot matter.

THE RULE FOR "IMPROVED", stated so it can be checked:
    among the settings whose orientation certainty is not below the value the
    defaults achieve, take the one with the highest sum of ridge support and
    ridge coverage.

The constraint is the important half. Without it the search maximises support
plus coverage alone and picks an envelope of 2.0 on all twelve images, which
lowers orientation certainty on all twelve - the measure Chapter 4 says to
weigh most heavily, because it is the only one that shares no machinery with
the Gabor filtering that produces the output. A rule that damages the primary
measure cannot be used to recommend a setting.
"""
import csv
import itertools
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fes import pipeline
from fes.config import DEFAULT_CONFIG, PipelineConfig
from fes.evaluation import quality
from fes.modules import m4_gabor as m4

FVC = r'C:\Users\jiany\Desktop\FVC2004'
OUT = os.path.join(REPO, "outputs")
os.makedirs(OUT, exist_ok=True)

TWELVE = [("DB1_B", "107_2"), ("DB1_B", "106_5"), ("DB1_B", "109_8"),
          ("DB2_B", "110_5"), ("DB2_B", "106_3"), ("DB2_B", "102_3"),
          ("DB3_B", "110_3"), ("DB3_B", "109_5"), ("DB3_B", "110_1"),
          ("DB4_B", "101_4"), ("DB4_B", "102_4"), ("DB4_B", "104_1")]

KERNELS, ENVELOPES = [11, 15, 19], [2.0, 3.0, 4.0]
GROWTHS, THRESHOLDS = [2, 4, 8, 12], [0.0, 2.5]
COMBOS = list(itertools.product(KERNELS, ENVELOPES, GROWTHS, THRESHOLDS))
DEFAULTS = (DEFAULT_CONFIG.tunables.gabor_kernel,
            DEFAULT_CONFIG.tunables.gabor_sigma,
            DEFAULT_CONFIG.tunables.segment_grow,
            DEFAULT_CONFIG.tunables.unrecoverable_amplitude)


def measure(db, name, kernel, envelope, growth, threshold):
    cfg = PipelineConfig(
        DEFAULT_CONFIG.calibration, DEFAULT_CONFIG.detection,
        DEFAULT_CONFIG.tunables.replace(
            gabor_kernel=kernel, gabor_sigma=envelope, segment_grow=growth,
            unrecoverable_amplitude=threshold))
    r = pipeline.run_file(os.path.join(FVC, db, name + ".tif"), cfg)
    den = r["preprocessed"]
    bg = cv2.GaussianBlur(den, (0, 0), 12)
    visible = (((bg.astype(np.int16) - den.astype(np.int16)) > 8)
               & (r["calibration"]["content"] > 0) & (r["mask"] > 0))
    genuine = cv2.dilate(visible.astype(np.uint8),
                         np.ones((3, 3), np.uint8)) > 0
    kept = r["region_map"] > m4.UNRECOVERABLE
    drawn = (r["binary"] < 128) & kept
    hit = int((drawn & genuine).sum())
    q = quality.before_after(r["input"], r["enhanced"], r["mask"])
    support = 100.0 * hit / max(int(drawn.sum()), 1)
    coverage = 100.0 * hit / max(int(genuine.sum()), 1)
    return {"support": support, "coverage": coverage,
            "ocl": q["ocl_after"], "score": support + coverage,
            "denoise": min(12.0, max(3.0, r["noise_sigma"]))}


print("%d combinations x %d images = %d runs"
      % (len(COMBOS), len(TWELVE), len(COMBOS) * len(TWELVE)))
print("defaults: kernel %s, envelope %s, growth %s, threshold %s\n" % DEFAULTS)

all_rows, best_rows = [], []
for db, name in TWELVE:
    table = {c: measure(db, name, *c) for c in COMBOS}
    for c, got in table.items():
        all_rows.append([db, name, c[0], c[1], c[2], c[3],
                         "%.1f" % got["support"], "%.1f" % got["coverage"],
                         "%.3f" % got["ocl"], repr(got["score"])])

    base = table[DEFAULTS]
    allowed = [c for c in COMBOS if table[c]["ocl"] >= base["ocl"]]
    best = max(allowed, key=lambda c: table[c]["score"]) if allowed \
        else DEFAULTS
    got = table[best]

    def arrow(before, after):
        if round(after) > round(before):
            return "up"
        return "down" if round(after) < round(before) else "remain"

    changed = ("none, the defaults are best" if best == DEFAULTS else
               ", ".join("%s %s" % (n, v) for n, v, d in
                         zip(("kernel", "envelope", "growth", "threshold"),
                             best, DEFAULTS) if v != d))
    best_rows.append([
        "%s %s" % (db.replace("_B", ""), name),
        "Kernel %d / Envelope %.1f / Block 16 / Denoise auto (%.1f) / "
        "Growth %d / Threshold %.1f"
        % (best[0], best[1], got["denoise"], best[2], best[3]),
        "%.0f to %.0f%% (%s)" % (base["support"], got["support"],
                                 arrow(base["support"], got["support"])),
        "%.0f to %.0f%% (%s)" % (base["coverage"], got["coverage"],
                                 arrow(base["coverage"], got["coverage"])),
        "%.3f to %.3f" % (base["ocl"], got["ocl"]),
        changed])
    print("%s %-6s  support %5.1f->%5.1f  coverage %5.1f->%5.1f  "
          "OCL %.3f->%.3f  | %s"
          % (db, name, base["support"], got["support"], base["coverage"],
             got["coverage"], base["ocl"], got["ocl"], changed))
    sys.stdout.flush()

with open(os.path.join(OUT, "table_4_10_best_settings.csv"), "w", newline="",
          encoding="utf-8") as handle:
    w = csv.writer(handle)
    w.writerow(["Image", "Best settings, all six values",
                "Ridge support", "Ridge coverage",
                "Orientation certainty", "What changed from the defaults"])
    w.writerows(best_rows)

with open(os.path.join(OUT, "best_settings_all_runs.csv"), "w", newline="",
          encoding="utf-8") as handle:
    w = csv.writer(handle)
    w.writerow(["database", "image", "kernel", "envelope", "growth",
                "threshold", "ridge support %", "ridge coverage %",
                "orientation certainty after", "raw support+coverage"])
    w.writerows(all_rows)

print("\nwrote table_4_10_best_settings.csv and best_settings_all_runs.csv")
