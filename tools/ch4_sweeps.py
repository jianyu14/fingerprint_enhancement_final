"""Chapter 4 parameter sweeps, from real pipeline runs on named images.

Every value written here comes from running fes.pipeline once, on the one
named image, at the one named setting. Nothing is averaged and nothing is
estimated. A sweep of five settings is five real runs of the whole pipeline.

Two CSVs are written per sweep:
  sweep_<name>.csv       laid out as the report table: the parameter values
                         across the top, one measure per row, printed to the
                         precision the report uses.
  sweep_<name>_raw.csv   the same runs at full precision, one row per
                         setting, so any printed value can be checked.

Definitions, so the numbers can be audited:
  orientation certainty after : quality.before_after(...)["ocl_after"],
                                measured over the segmented print.
  ridge support               : share of drawn ridge pixels that coincide
                                with a region darker than its local
                                background in the preprocessed capture.
  ridge coverage              : share of that visible ridge which the output
                                reproduces.
  unrecoverable percentage    : region_stats["unrecoverable_pct"].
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
PRIMARY = ("DB1_B", "107_2")

SWEEPS = [
    ("kernel", "gabor_kernel", "Gabor kernel size", [7, 11, 15, 19, 23], "4"),
    ("envelope", "gabor_sigma", "Gabor envelope width",
     [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], "1"),
    ("blocksize", "block_size", "Block size", [8, 16, 24, 32], "8"),
    ("denoise", "denoise_strength", "Denoise strength",
     [0.0, 5.0, 10.0, 15.0, 20.0], "5"),
    ("growth", "segment_grow", "Boundary growth", [0, 4, 8, 12, 16], "4"),
    ("threshold", "unrecoverable_amplitude", "Unrecoverable threshold",
     [0.0, 3.0, 6.0, 9.0, 12.0, 15.0], "3"),
]

# label, key, decimal places used in the report
MEASURES = [("Orientation certainty after (up)", "ocl_after", 3),
            ("Ridge support % (up)", "support", 1),
            ("Ridge coverage % (up)", "coverage", 1),
            ("Print unrecoverable %", "unrec", 1)]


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
    return {
        "ocl_before": q["ocl_before"], "ocl_after": q["ocl_after"],
        "coh_before": q["coherence_before"],
        "coh_after": q["coherence_after"],
        "area_before": q["valid_ridge_area_pct_before"],
        "area_after": q["valid_ridge_area_pct_after"],
        "support": 100.0 * hit / max(int(drawn.sum()), 1),
        "coverage": 100.0 * hit / max(int(genuine.sum()), 1),
        "unrec": r["region_stats"]["unrecoverable_pct"],
    }


def sweep(db, name, tag, field, label, values, step):
    """Run one parameter across its values on one image, and write both CSVs."""
    print("\n%s, %s %s, step %s - %d real runs"
          % (label, db, name, step, len(values)))
    default = getattr(DEFAULT_CONFIG.tunables, field)
    settings, results = [], []
    for value in values:
        results.append(run(db, name, **{field: value}))
        settings.append("%s (default)" % value if value == default
                        else str(value))
    if field == "denoise_strength":
        results.append(run(db, name, denoise_strength=None))
        settings.append("automatic (default)")

    for setting, got in zip(settings, results):
        print("   %-20s OCL %.3f  support %5.1f  coverage %5.1f  unrec %5.1f"
              % (setting, got["ocl_after"], got["support"], got["coverage"],
                 got["unrec"]))
    sys.stdout.flush()

    stem = "sweep_%s_%s_%s" % (tag, db.replace("_B", ""), name)

    # laid out exactly as the report table
    head = ["%s - %s %s" % (label, db, name)] + settings
    body = [[m_label] + ["%.*f" % (places, got[key]) for got in results]
            for m_label, key, places in MEASURES]
    with open(os.path.join(OUT, stem + ".csv"), "w", newline="",
              encoding="utf-8") as handle:
        csv.writer(handle).writerows([head] + body)

    # the same runs, full precision, one row per setting
    with open(os.path.join(OUT, stem + "_raw.csv"), "w", newline="",
              encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["database", "image", "parameter", "setting",
                    "orientation_certainty_after", "ridge_support_pct",
                    "ridge_coverage_pct", "unrecoverable_pct"])
        for setting, got in zip(settings, results):
            w.writerow([db, name, label, setting, repr(got["ocl_after"]),
                        repr(got["support"]), repr(got["coverage"]),
                        repr(got["unrec"])])
    print("   -> %s.csv and %s_raw.csv" % (stem, stem))
    return stem


print("=== 3. the twelve selected images at the default settings ===")
rows, raw_rows = [], []
for db, name in TWELVE:
    got = run(db, name)
    rows.append([db, name,
                 "%.3f" % got["ocl_before"], "%.3f" % got["ocl_after"],
                 "%.3f" % got["coh_before"], "%.3f" % got["coh_after"],
                 "%.1f" % got["area_before"], "%.1f" % got["area_after"],
                 "%.1f" % got["support"], "%.1f" % got["coverage"]])
    raw_rows.append([db, name] + [repr(got[k]) for k in
                                  ("ocl_before", "ocl_after", "coh_before",
                                   "coh_after", "area_before", "area_after",
                                   "support", "coverage")])
    print("  %s %-6s OCL %.3f -> %.3f  support %5.1f  coverage %5.1f"
          % (db, name, got["ocl_before"], got["ocl_after"], got["support"],
             got["coverage"]))
    sys.stdout.flush()

HEAD = ["database", "image", "orientation certainty before",
        "orientation certainty after", "coherence before", "coherence after",
        "valid ridge area % before", "valid ridge area % after",
        "ridge support %", "ridge coverage %"]
for suffix, data in (("", rows), ("_raw", raw_rows)):
    with open(os.path.join(OUT, "twelve_images_default_settings%s.csv"
                           % suffix), "w", newline="",
              encoding="utf-8") as handle:
        csv.writer(handle).writerows([HEAD] + data)
print("  -> twelve_images_default_settings.csv and _raw.csv")

by_db = {}
for row, (db, _n) in zip(rows, TWELVE):
    by_db.setdefault(db, []).append(float(row[2]))
means = {db: sum(v) / len(v) for db, v in by_db.items()}
worst_db = min(means, key=means.get)
worst_image = min((float(r[2]), r[1]) for r in rows if r[0] == worst_db)[1]
print("\nmean orientation certainty before enhancement, per database:")
for db in ("DB1_B", "DB2_B", "DB3_B", "DB4_B"):
    print("   %s %.3f" % (db, means[db]))
print("lowest: %s; its poorest image: %s" % (worst_db, worst_image))

print("\n=== 1. parameter sweeps, all on %s %s ===" % PRIMARY)
index = []
for tag, field, label, values, step in SWEEPS:
    stem = sweep(PRIMARY[0], PRIMARY[1], tag, field, label, values, step)
    index.append([stem + ".csv", "%s %s" % PRIMARY, label, step, len(values)])

print("\n=== 2. unrecoverable threshold on the poorest capture ===")
stem = sweep(worst_db, worst_image, "threshold", "unrecoverable_amplitude",
             "Unrecoverable threshold", [0.0, 3.0, 6.0, 9.0, 12.0, 15.0], "3")
index.append([stem + ".csv", "%s %s" % (worst_db, worst_image),
              "Unrecoverable threshold", "3", 6])

with open(os.path.join(OUT, "sweep_index.csv"), "w", newline="",
          encoding="utf-8") as handle:
    w = csv.writer(handle)
    w.writerow(["csv file", "image used", "parameter swept", "step",
                "settings run"])
    w.writerows(index)
    w.writerow(["twelve_images_default_settings.csv", "the twelve",
                "defaults, no sweep", "", 12])
print("\nwrote sweep_index.csv")
