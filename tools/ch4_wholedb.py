"""Whole-database run: all 320 images, four databases, default settings.

Uses fes.evaluation.experiments.evaluate, the same code path as
    python run.py evaluate --root <FVC2004> --database DB1_B --out outputs
so the per-image and summary CSVs it writes are the tool's own output.
"""
import csv
import os
import shutil
import sys

REPO = r'C:\Users\jiany\Desktop\fingerprint_enhancement_final'
sys.path.insert(0, REPO)
from fes.evaluation import experiments

FVC = r'C:\Users\jiany\Desktop\FVC2004'
OUT = os.path.join(REPO, "outputs")
os.makedirs(OUT, exist_ok=True)

MEASURES = [("ocl", "orientation certainty", 3),
            ("coherence", "coherence", 3),
            ("gabor_quality", "Gabor response", 3),
            ("valid_ridge_area_pct", "valid ridge area %", 1)]

summary_rows = []
for db in ("DB1_B", "DB2_B", "DB3_B", "DB4_B"):
    work = os.path.join(OUT, "eval_%s" % db)
    frame, _summary = experiments.evaluate(FVC, [db], out_dir=work,
                                           verbose=False)
    shutil.copyfile(os.path.join(work, "quality_per_image.csv"),
                    os.path.join(OUT, "wholedb_per_image_%s.csv" % db))
    print("=== %s: %d images ===" % (db, len(frame)))
    for key, label, places in MEASURES:
        before = frame["%s_before" % key].astype(float)
        after = frame["%s_after" % key].astype(float)
        improved = 100.0 * float((after > before).mean())
        fmt = "%%.%df" % places
        summary_rows.append([db, label, fmt % before.mean(),
                             fmt % after.mean(), "%.1f" % improved,
                             str(len(frame))])
        print("   %-22s %s -> %s   improved on %.1f%% of images"
              % (label, fmt % before.mean(), fmt % after.mean(), improved))
    sys.stdout.flush()

path = os.path.join(OUT, "wholedb_summary_all_databases.csv")
with open(path, "w", newline="", encoding="utf-8") as handle:
    w = csv.writer(handle)
    w.writerow(["database", "measure", "mean before", "mean after",
                "% of images improved", "images"])
    w.writerows(summary_rows)
print("\nwrote", os.path.basename(path))
