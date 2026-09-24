"""Unrecoverable threshold sweep at the settings used in the report.

Settings: 0.0, 2.5, 3.0, 6.0, 9.0, 12.0, 15.0.

2.5 is the default and 0 and 15 are the ends of the range the interface
offers, so the table covers the minimum, the maximum and the default. The
spacing between 0, 2.5 and 3.0 is closer than the rest; that is deliberate,
because the default sits there and the chapter needs a row for it.

All seven are run here in one pass over the twelve images, so every value in
the table comes from the same run rather than from two runs joined together.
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
VALUES = [0.0, 2.5, 3.0, 6.0, 9.0, 12.0, 15.0]
DEFAULT = DEFAULT_CONFIG.tunables.unrecoverable_amplitude


def measure(db, name, value):
    cfg = PipelineConfig(
        DEFAULT_CONFIG.calibration, DEFAULT_CONFIG.detection,
        DEFAULT_CONFIG.tunables.replace(unrecoverable_amplitude=value))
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


print("Unrecoverable threshold: %s"
      % ", ".join("%g" % v for v in VALUES))
print("%d settings x %d images = %d runs\n"
      % (len(VALUES), len(TWELVE), len(VALUES) * len(TWELVE)))

rows = []
for db, name in TWELVE:
    for value in VALUES:
        got = measure(db, name, value)
        setting = "%g (default)" % value if value == DEFAULT else "%g" % value
        rows.append([db, name, "Unrecoverable threshold", setting,
                     "%.3f" % got["ocl_after"], "%.1f" % got["support"],
                     "%.1f" % got["coverage"], "%.1f" % got["unrec"],
                     repr(got["ocl_after"]), repr(got["support"]),
                     repr(got["coverage"]), repr(got["unrec"])])
    print("   %s %-6s done" % (db, name))
    sys.stdout.flush()

path = os.path.join(OUT, "allimages_threshold.csv")
with open(path, "w", newline="", encoding="utf-8") as handle:
    w = csv.writer(handle)
    w.writerow(["database", "image", "parameter", "setting",
                "orientation certainty after", "ridge support %",
                "ridge coverage %", "unrecoverable %",
                "raw orientation certainty", "raw ridge support",
                "raw ridge coverage", "raw unrecoverable"])
    w.writerows(rows)
print("\nwrote allimages_threshold.csv")

print("\nmean of the twelve, for checking against the table:")
print("  threshold : " + "".join("%9g" % v for v in VALUES))
for key, label, places in (("raw orientation certainty",
                            "certainty ", 3),
                           ("raw ridge support", "support   ", 1),
                           ("raw ridge coverage", "coverage  ", 1),
                           ("raw unrecoverable", "discarded ", 1)):
    line = "  " + label + ":"
    for value in VALUES:
        setting = "%g (default)" % value if value == DEFAULT else "%g" % value
        vals = [float(r[8 + ["raw orientation certainty", "raw ridge support",
                             "raw ridge coverage",
                             "raw unrecoverable"].index(key)])
                for r in rows if r[3] == setting]
        line += "%9.*f" % (places, sum(vals) / len(vals))
    print(line)
