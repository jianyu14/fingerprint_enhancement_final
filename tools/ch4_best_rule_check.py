"""Does the "best setting" rule pick settings the rest of the chapter calls bad?

The rule used in best_settings_per_image.csv maximises ridge support plus
ridge coverage. It does not look at orientation certainty at all, and
orientation certainty is the measure Chapter 4 says to weigh most heavily,
because it is the only one that shares no machinery with the Gabor filtering
that produces the output.

This reads the runs already recorded and reports, for each image, what each
of two rules would choose:
    rule A  support + coverage                    (the rule as used)
    rule B  support + coverage, orientation
            certainty not allowed to fall below
            the value the defaults achieve        (a constrained version)

Nothing is re-run. Every number comes from best_settings_all_runs.csv.
"""
import csv
import os
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "outputs")
SRC = os.path.join(OUT, "best_settings_all_runs.csv")
DEFAULT = ("15", "3.0", "8", "2.5")

if not os.path.exists(SRC):
    raise SystemExit("NOT RUN: best_settings_all_runs.csv is missing")

runs = defaultdict(dict)
with open(SRC, encoding="utf-8") as handle:
    for r in csv.DictReader(handle):
        key = (r["kernel"], r["envelope"], r["growth"], r["threshold"])
        runs[(r["database"], r["image"])][key] = {
            "support": float(r["ridge support %"]),
            "coverage": float(r["ridge coverage %"]),
            "ocl": float(r["orientation certainty after"]),
            "score": float(r["raw score support+coverage"])}

rows = []
print("%-12s %-28s %-28s" % ("image", "rule A: support+coverage",
                             "rule B: certainty not worsened"))
for image, table in runs.items():
    base = table[DEFAULT]
    a = max(table, key=lambda k: table[k]["score"])
    allowed = [k for k in table if table[k]["ocl"] >= base["ocl"]]
    b = max(allowed, key=lambda k: table[k]["score"]) if allowed else DEFAULT
    rows.append([image[0], image[1],
                 "/".join(a), "%.1f" % table[a]["support"],
                 "%.1f" % table[a]["coverage"], "%.3f" % table[a]["ocl"],
                 "/".join(b), "%.1f" % table[b]["support"],
                 "%.1f" % table[b]["coverage"], "%.3f" % table[b]["ocl"],
                 "%.3f" % base["ocl"]])
    print("%-4s %-7s %-12s OCL %.3f      %-12s OCL %.3f   (default %.3f)"
          % (image[0], image[1], "/".join(a), table[a]["ocl"],
             "/".join(b), table[b]["ocl"], base["ocl"]))

worse = sum(1 for r in rows if float(r[5]) < float(r[10]))
print("\nrule A picks a setting with LOWER orientation certainty than the "
      "defaults on %d of %d images" % (worse, len(rows)))

path = os.path.join(OUT, "best_settings_rule_comparison.csv")
with open(path, "w", newline="", encoding="utf-8") as handle:
    w = csv.writer(handle)
    w.writerow(["database", "image",
                "rule A setting (kernel/envelope/growth/threshold)",
                "A support %", "A coverage %", "A orientation certainty",
                "rule B setting", "B support %", "B coverage %",
                "B orientation certainty", "orientation certainty at defaults"])
    w.writerows(rows)
print("wrote best_settings_rule_comparison.csv")
