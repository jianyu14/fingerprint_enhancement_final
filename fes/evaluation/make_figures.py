# Evaluation - figure generation for the results section.
"""Produces the before/after grids and stage figures used to report results.

    python -m evaluation.make_figures --root <dataset> --out outputs

Images are drawn at random from person01 to person14 across all three noise
levels, so the figures show typical behaviour rather than selected successes.
The random seed is a parameter and is recorded in the file names, which keeps
the figures reproducible.
"""

import argparse
import os

import cv2
import numpy as np

from evaluation import groundtruth, metrics
from evaluation.run_evaluation import LEVELS, collect
from pipeline import pipeline

_LABEL_HEIGHT = 26
_PANEL = (210, 280)                     # (width, height) of one panel


def _panel(image, caption, size=_PANEL):
    """One captioned panel of a grid."""
    if image.ndim == 2:
        block = cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_GRAY2BGR)
    else:
        block = cv2.resize(image, size)
    block = cv2.copyMakeBorder(block, 0, _LABEL_HEIGHT, 0, 0,
                               cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.rectangle(block, (0, size[1]), (size[0], size[1] + _LABEL_HEIGHT),
                  (60, 60, 60), -1)
    cv2.putText(block, caption[:34], (5, size[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                cv2.LINE_AA)
    return cv2.copyMakeBorder(block, 2, 2, 2, 2, cv2.BORDER_CONSTANT,
                              value=(200, 200, 200))


def before_after_grid(entries, columns=4):
    """A grid of input/enhanced pairs, two rows per band of images."""
    bands = []
    for start in range(0, len(entries), columns):
        block = entries[start:start + columns]
        top = [_panel(r["input"], f"{n} (input)") for n, r in block]
        bottom = [_panel(r["binary"], "enhanced") for _, r in block]
        while len(top) < columns:
            blank = np.full((top[0].shape[0], top[0].shape[1], 3), 255,
                            np.uint8)
            top.append(blank)
            bottom.append(blank)
        bands.append(np.vstack([np.hstack(top), np.hstack(bottom)]))
    return np.vstack(bands)


def stage_grid(result, name):
    """The intermediate stages of one image, side by side."""
    stages = result["stages"]
    panels = [_panel(result["input"], f"{name} (input)")]
    panels += [_panel(image, title) for title, image in stages.items()]
    return np.hstack(panels)


def region_grid(entries):
    """Input, three-region classification and result, for several images."""
    rows = []
    for name, result in entries:
        rows.append(np.hstack([
            _panel(result["input"], f"{name} (input)"),
            _panel(result["preprocessed"], "denoised"),
            _panel(pipeline.region_overlay(result), "region mask"),
            _panel(result["enhanced"], "enhanced"),
            _panel(result["binary"], "binary ridges"),
        ]))
    return np.vstack(rows)


def validation_grid(entries):
    """The ridge-validation overlay for several images."""
    rows = []
    for name, result, overlay, agreement in entries:
        rows.append(np.hstack([
            _panel(result["input"], f"{name} (input)"),
            _panel(result["binary"], "enhanced ridges"),
            _panel(overlay, f"validated {agreement:.0f}% supported"),
        ]))
    return np.vstack(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--per-level", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    sample = collect(args.root, args.per_level, args.seed)

    by_level = {level: [] for level in LEVELS}
    region_entries, validation_entries = [], []
    first_stage_written = False

    for index, (altered, clean_path, level, person, impression) in \
            enumerate(sample):
        image = cv2.imread(altered, cv2.IMREAD_GRAYSCALE)
        clean = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
        want_stages = not first_stage_written
        result = pipeline.run(image, want_stages=want_stages)
        name = f"{person}_{impression}"

        by_level[level].append((name, result))

        if want_stages:
            path = os.path.join(args.out, "figure_pipeline_stages.png")
            cv2.imwrite(path, stage_grid(result, f"{name} {level}"))
            print("wrote", path)
            first_stage_written = True

        if len(region_entries) < 4:
            region_entries.append((f"{name} {level}", result))
        if len(validation_entries) < 4:
            overlay, agreement = pipeline.validation_overlay(result)
            validation_entries.append((f"{name} {level}", result, overlay,
                                       agreement))

    for level, entries in by_level.items():
        if not entries:
            continue
        path = os.path.join(args.out,
                            f"figure_before_after_{level.lower()}.png")
        cv2.imwrite(path, before_after_grid(entries))
        print("wrote", path)

    path = os.path.join(args.out, "figure_region_mask.png")
    cv2.imwrite(path, region_grid(region_entries))
    print("wrote", path)

    path = os.path.join(args.out, "figure_validation.png")
    cv2.imwrite(path, validation_grid(validation_entries))
    print("wrote", path)


if __name__ == "__main__":
    main()
