"""Re-run the two sweeps whose values did not cover their full range.

Gabor kernel size ran 7, 11, 15, 19, 23 and stopped short of the maximum the
interface offers, which is 25. It now runs 7 to 25 in steps of 2, which is
the step the control itself uses, so the minimum, the maximum and the default
of 15 are all present.

Unrecoverable threshold ran 0, 3, 6, 9, 12, 15. Those are evenly spaced and
cover the range, but they miss the default of 2.5, so the table had no row
for the setting the system actually ships with. It now runs 0 to 15 in steps
of 2.5, which covers the range evenly and includes the default.

Every image is run at every setting, as before. Only these two parameters are
re-run; the other four already cover their minimum, maximum and default.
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

TWELVE = [("DB1_B", "107_2"), ("DB1_B", "106_5"), ("DB1_B", "109_8"),
          ("DB2_B", "110_5"), ("DB2_B", "106_3"), ("DB2_B", "102_3"),
          ("DB3_B", "110_3"), ("DB3_B", "109_5"), ("DB3_B", "110_1"),
          ("DB4_B", "101_4"), ("DB4_B", "102_4"), ("DB4_B", "104_1")]

SWEEPS = [
    ("kernel", "gabor_kernel", "Gabor kernel size",
     [7, 9, 11, 13, 15, 17, 19, 21, 23, 25], "2"),
    ("threshold", "unrecoverable_amplitude", "Unrecoverable threshold",
     [0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0], "2.5"),
]


def measure(db, name, field, value):
    cfg = PipelineConfig(DEFAULT_CONFIG.calibration, DEFAULT_CONFIG.detection,
                         DEFAULT_CONFIG.tunables.replace(**{field: value}))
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


for tag, field, label, values, step in SWEEPS:
    default = getattr(DEFAULT_CONFIG.tunables, field)
    print("\n=== %s: %s, step %s, %d settings x %d images ==="
          % (label, "%g to %g" % (values[0], values[-1]), step, len(values),
             len(TWELVE)))
    print("    minimum %g, maximum %g and default %g are all present"
          % (values[0], values[-1], default))
    rows = []
    for db, name in TWELVE:
        for value in values:
            got = measure(db, name, field, value)
            setting = "%g (default)" % value if value == default else "%g" % value
            rows.append([db, name, label, setting,
                         "%.3f" % got["ocl_after"], "%.1f" % got["support"],
                         "%.1f" % got["coverage"], "%.1f" % got["unrec"],
                         repr(got["ocl_after"]), repr(got["support"]),
                         repr(got["coverage"]), repr(got["unrec"])])
        print("    %s %-6s done" % (db, name))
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
    print("    rewrote allimages_%s.csv" % tag)

print("\nnow re-run:  py tools\\ch4_mean_tables.py")
print("and:         py tools\\ch4_direction_summary.py")
