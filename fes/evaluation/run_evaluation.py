# Evaluation - batch experiment runner.
"""Runs the pipeline over a random sample of the dataset and reports metrics.

    python -m evaluation.run_evaluation --root <dataset> --per-level 40

Only person01 to person14 are used. Those are the noise-degraded prints this
system targets; person15 onward are the untouched, much smaller SOCOFing
images carrying structural damage (obliteration, central rotation, Z-cut),
which is a different problem and outside the stated scope.

Results are written as a CSV of per-image scores plus a per-level summary, so
the experimental section of the report can be produced from measured numbers
rather than from selected examples.
"""

import argparse
import os
import random
import re

import cv2
import numpy as np
import pandas as pd

from evaluation import groundtruth, metrics
from pipeline import pipeline

LEVELS = ("Simple", "Medium", "Hard")
_NAME = re.compile(r"^(person\d+)_(\d+)_(simple|medium|hard)\.bmp$", re.I)

# person15 onward carry structural damage rather than noise, and are excluded.
MAX_PERSON = 14


def _in_scope(person):
    match = re.search(r"\d+", person)
    return bool(match) and int(match.group()) <= MAX_PERSON


def collect(root, per_level, seed=0):
    """Choose a random sample of altered images with a clean twin available."""
    rng = random.Random(seed)
    chosen = []
    for level in LEVELS:
        folder = os.path.join(root, "Altered", level)
        if not os.path.isdir(folder):
            continue
        candidates = []
        for name in sorted(os.listdir(folder)):
            match = _NAME.match(name)
            if not match or not _in_scope(match.group(1)):
                continue
            twin = os.path.join(root, "Real",
                                f"{match.group(1)}_{match.group(2)}.bmp")
            if os.path.exists(twin):
                candidates.append((os.path.join(folder, name), twin, level,
                                   match.group(1), match.group(2)))
        rng.shuffle(candidates)
        chosen.extend(candidates[:per_level])
    return chosen


def evaluate_one(altered_path, clean_path, level):
    """Enhance one image and score it against its clean twin."""
    altered = cv2.imread(altered_path, cv2.IMREAD_GRAYSCALE)
    clean = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
    if altered is None or clean is None:
        raise FileNotFoundError(altered_path)
    if clean.shape != altered.shape:
        clean = cv2.resize(clean, (altered.shape[1], altered.shape[0]))

    result = pipeline.run(altered)
    true_mask, true_ridges = groundtruth.for_level(clean, level)
    rotated_clean = groundtruth.rotate(clean, groundtruth.LEVEL_ROTATION[level],
                                       border_value=255)
    scores = metrics.evaluate(result, true_mask, true_ridges, rotated_clean)
    return result, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True,
                        help="dataset root containing Real/ and Altered/")
    parser.add_argument("--per-level", type=int, default=30,
                        help="images sampled from each noise level")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs",
                        help="directory for the CSV results")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sample = collect(args.root, args.per_level, args.seed)
    print(f"Evaluating {len(sample)} images "
          f"({args.per_level} per level, seed {args.seed})")

    rows = []
    for index, (altered, clean, level, person, impression) in enumerate(sample, 1):
        try:
            _, scores = evaluate_one(altered, clean, level)
        except Exception as error:                 # keep the batch running
            print(f"  [{index}/{len(sample)}] FAILED {os.path.basename(altered)}: {error}")
            continue
        scores.update({"image": os.path.basename(altered), "level": level,
                       "person": person, "impression": impression})
        rows.append(scores)
        if index % 10 == 0:
            print(f"  [{index}/{len(sample)}] done")

    frame = pd.DataFrame(rows)
    per_image = os.path.join(args.out, "evaluation_per_image.csv")
    frame.to_csv(per_image, index=False)

    numeric = [c for c in frame.columns
               if frame[c].dtype.kind in "fi" and c != "impression"]
    summary = frame.groupby("level")[numeric].mean().reindex(LEVELS)
    summary["images"] = frame.groupby("level").size().reindex(LEVELS)
    summary_path = os.path.join(args.out, "evaluation_summary.csv")
    summary.to_csv(summary_path)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 40)
    print("\nPer-level means:")
    print(summary.round(3).to_string())
    print(f"\nWritten: {per_image}\n         {summary_path}")


if __name__ == "__main__":
    main()
