"""Build the Chapter 4 sweep tables as the mean of the twelve selected images.

Each cell is the mean over the twelve images of a real pipeline run at that
setting. The runs behind every cell are in allimages_<parameter>.csv, one row
per image per setting, so any mean here can be recomputed by hand.

Alongside each table the spread is written, because a mean on its own hides
whether the twelve agree. For each setting the minimum and maximum across the
twelve are given, and the direction summary states how many images move which
way from the first setting to the last.
"""
import csv
import os
from collections import OrderedDict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "outputs")

SWEEPS = [("kernel", "Gabor kernel size", "2"),
          ("envelope", "Gabor envelope width", "1"),
          ("blocksize", "Block size", "8"),
          ("denoise", "Denoise strength", "5"),
          ("growth", "Boundary growth", "4"),
          ("threshold", "Unrecoverable threshold", "2.5")]

DEFAULTS = {"Gabor kernel size": "15", "Gabor envelope width": "3.0",
            "Block size": "16", "Denoise strength": "",
            "Boundary growth": "8", "Unrecoverable threshold": "2.5"}

MEASURES = [("Orientation certainty after (up)", "raw orientation certainty",
             3),
            ("Ridge support % (up)", "raw ridge support", 1),
            ("Ridge coverage % (up)", "raw ridge coverage", 1),
            ("Print unrecoverable %", "raw unrecoverable", 1)]

for tag, label, step in SWEEPS:
    src = os.path.join(OUT, "allimages_%s.csv" % tag)
    if not os.path.exists(src):
        print("NOT RUN: %s" % os.path.basename(src))
        continue
    with open(src, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    settings = list(OrderedDict.fromkeys(r["setting"] for r in rows))
    images = sorted({(r["database"], r["image"]) for r in rows})

    header = ["%s - mean of the twelve images" % label]
    for s in settings:
        # Some sweeps already mark the default in the setting itself; only
        # add the marker where it is not there already, so it never doubles.
        if "(default)" in s or s != DEFAULTS[label]:
            header.append(s)
        else:
            header.append("%s (default)" % s)

    body, spread = [], []
    for m_label, key, places in MEASURES:
        means, ranges = [], []
        for s in settings:
            vals = [float(r[key]) for r in rows if r["setting"] == s]
            means.append("%.*f" % (places, sum(vals) / len(vals)))
            ranges.append("%.*f to %.*f" % (places, min(vals), places,
                                            max(vals)))
        body.append([m_label] + means)
        spread.append([m_label + ", range across the twelve"] + ranges)

    path = os.path.join(OUT, "table_%s_mean_of_twelve.csv" % tag)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerows([header] + body)
        w.writerow([])
        w.writerow(["spread behind each mean, %d images, step %s"
                    % (len(images), step)])
        w.writerows(spread)
    print("wrote %s  (%d settings x %d images)"
          % (os.path.basename(path), len(settings), len(images)))
