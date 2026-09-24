"""How consistently the twelve images move, per parameter and per measure.

No image is privileged. For each measure the direction is taken from the
first setting to the last, separately for each of the twelve images, and the
result is a count: how many rise, how many fall, how many stay flat.

The flat band exists so that floating-point noise is not reported as a trend.
It is 0.002 for the 0 to 1 measures and 0.5 percentage points for the rest,
and it is written into the CSV so the reader can see the rule applied.
"""
import csv
import os
from collections import OrderedDict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "outputs")

SWEEPS = [("kernel", "Gabor kernel size"),
          ("envelope", "Gabor envelope width"),
          ("blocksize", "Block size"),
          ("denoise", "Denoise strength"),
          ("growth", "Boundary growth"),
          ("threshold", "Unrecoverable threshold")]

MEASURES = [("Orientation certainty", "raw orientation certainty", 0.002),
            ("Ridge support", "raw ridge support", 0.5),
            ("Ridge coverage", "raw ridge coverage", 0.5),
            ("Print unrecoverable", "raw unrecoverable", 0.5)]


def verdict(rises, falls, flat, total):
    """Plain wording for what the twelve did, without overstating it."""
    if rises == total:
        return "rises on all %d" % total
    if falls == total:
        return "falls on all %d" % total
    if flat == total:
        return "flat on all %d" % total
    biggest = max(rises, falls, flat)
    if biggest <= total / 2:
        return "no consistent direction"
    word = {rises: "rises", falls: "falls", flat: "flat"}[biggest]
    return "%s on %d of %d" % (word, biggest, total)


rows = []
for tag, label in SWEEPS:
    src = os.path.join(OUT, "allimages_%s.csv" % tag)
    if not os.path.exists(src):
        print("NOT RUN: allimages_%s.csv" % tag)
        continue
    with open(src, encoding="utf-8") as handle:
        data = list(csv.DictReader(handle))
    settings = list(OrderedDict.fromkeys(r["setting"] for r in data))
    images = list(OrderedDict.fromkeys((r["database"], r["image"])
                                       for r in data))
    first, last = settings[0], settings[-1]

    for m_label, key, tol in MEASURES:
        rises = falls = flat = 0
        for image in images:
            a = [float(r[key]) for r in data
                 if (r["database"], r["image"]) == image
                 and r["setting"] == first][0]
            b = [float(r[key]) for r in data
                 if (r["database"], r["image"]) == image
                 and r["setting"] == last][0]
            if b - a > tol:
                rises += 1
            elif a - b > tol:
                falls += 1
            else:
                flat += 1
        rows.append([label, "%s to %s" % (first, last), m_label, rises, falls,
                     flat, len(images),
                     verdict(rises, falls, flat, len(images)), tol])
        print("%-24s %-22s %s" % (label, m_label,
                                  verdict(rises, falls, flat, len(images))))

path = os.path.join(OUT, "allimages_direction_summary.csv")
with open(path, "w", newline="", encoding="utf-8") as handle:
    w = csv.writer(handle)
    w.writerow(["parameter", "swept from/to", "measure", "images rising",
                "images falling", "images flat", "images total",
                "what the twelve do", "flat tolerance"])
    w.writerows(rows)
print("\nrewrote allimages_direction_summary.csv, with no reference image")
