"""Every parameter swept on every one of the twelve selected images.

The report shows one named image per parameter, because a table of twelve
images per parameter would be six tables of twelve rows and unreadable. This
script produces the evidence that the pattern in that one table is not
peculiar to that one image: it runs all six sweeps on all twelve images and
records, for each parameter, how many of the twelve move in the same
direction as the image shown.

Direction is measured from the first setting to the last, per image, per
measure. An image counts as rising if the last value exceeds the first by
more than the tolerance, falling if it is below by more than the tolerance,
and flat otherwise. The tolerance keeps floating-point noise out of the
count; it is stated in the CSV.

Outputs, all in outputs/:
    allimages_<parameter>.csv        one row per image per setting
    allimages_direction_summary.csv  the counts the report quotes
"""
import csv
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

SWEEPS = [
    ("kernel", "gabor_kernel", "Gabor kernel size", [7, 11, 15, 19, 23]),
    ("envelope", "gabor_sigma", "Gabor envelope width",
     [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
    ("blocksize", "block_size", "Block size", [8, 16, 24, 32]),
    ("denoise", "denoise_strength", "Denoise strength",
     [0.0, 5.0, 10.0, 15.0, 20.0]),
    ("growth", "segment_grow", "Boundary growth", [0, 4, 8, 12, 16]),
    ("threshold", "unrecoverable_amplitude", "Unrecoverable threshold",
     [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]),
]

MEASURES = [("orientation certainty", "ocl_after", 0.002),
            ("ridge support", "support", 0.5),
            ("ridge coverage", "coverage", 0.5),
            ("unrecoverable", "unrec", 0.5)]


def run(db, name, **changes):
    cfg = PipelineConfig(DEFAULT_CONFIG.calibration, DEFAULT_CONFIG.detection,
                         DEFAULT_CONFIG.tunables.replace(**changes))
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
    return {"ocl_after": q["ocl_after"],
            "support": 100.0 * hit / max(int(drawn.sum()), 1),
            "coverage": 100.0 * hit / max(int(genuine.sum()), 1),
            "unrec": r["region_stats"]["unrecoverable_pct"]}


def direction(first, last, tolerance):
    if last - first > tolerance:
        return "rises"
    if first - last > tolerance:
        return "falls"
    return "flat"


summary = []
for tag, field, label, values in SWEEPS:
    print("\n=== %s, %d settings on %d images ==="
          % (label, len(values), len(TWELVE)))
    rows, per_image = [], {}
    for db, name in TWELVE:
        got = [run(db, name, **{field: v}) for v in values]
        per_image[(db, name)] = got
        for value, g in zip(values, got):
            rows.append([db, name, label, value,
                         "%.3f" % g["ocl_after"], "%.1f" % g["support"],
                         "%.1f" % g["coverage"], "%.1f" % g["unrec"],
                         repr(g["ocl_after"]), repr(g["support"]),
                         repr(g["coverage"]), repr(g["unrec"])])
        print("   %s %-6s done" % (db, name))
        sys.stdout.flush()

    path = os.path.join(OUT, "allimages_%s.csv" % tag)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["database", "image", "parameter", "setting",
                    "orientation certainty after", "ridge support %",
                    "ridge coverage %", "unrecoverable %",
                    "raw orientation certainty", "raw ridge support",
                    "raw ridge coverage", "raw unrecoverable"])
        w.writerows(rows)
    print("   wrote allimages_%s.csv" % tag)

    for m_label, key, tol in MEASURES:
        counts = {"rises": 0, "falls": 0, "flat": 0}
        for got in per_image.values():
            counts[direction(got[0][key], got[-1][key], tol)] += 1
        shown = direction(per_image[("DB1_B", "107_2")][0][key],
                          per_image[("DB1_B", "107_2")][-1][key], tol)
        summary.append([label, "%s to %s" % (values[0], values[-1]), m_label,
                        shown, counts["rises"], counts["falls"],
                        counts["flat"], counts[shown], tol])
        print("      %-22s DB1 107_2 %-6s | of twelve: %d rise, %d fall, "
              "%d flat" % (m_label, shown, counts["rises"], counts["falls"],
                           counts["flat"]))

path = os.path.join(OUT, "allimages_direction_summary.csv")
with open(path, "w", newline="", encoding="utf-8") as handle:
    w = csv.writer(handle)
    w.writerow(["parameter", "swept from/to", "measure",
                "direction on DB1_B 107_2", "images rising", "images falling",
                "images flat", "images agreeing with 107_2",
                "flat tolerance"])
    w.writerows(summary)
print("\nwrote allimages_direction_summary.csv")
