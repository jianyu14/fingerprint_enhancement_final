# Evaluation - the experiments that produce the reported results.
"""Sampling, batch scoring, figure generation and threshold calibration.

These were three separate command-line scripts. They share the same sampling
and the same per-image scoring, so they are one module here and are reached
through the single entry point:

    python run.py evaluate  --root <dataset> --per-level 40
    python run.py figures   --root <dataset>
    python run.py calibrate --root <dataset>

Only person01 to person14 are sampled. Those are the noise-degraded prints
this system targets; person15 onward are the untouched, much smaller source
images carrying structural damage, which is a different problem and outside
the stated scope.
"""

import os
import random
import re

import cv2
import numpy as np
import pandas as pd

from ..config import DEFAULT_CONFIG
from ..modules import m1_preprocess as m1
from ..modules import m2_orientation as m2
from ..modules import m3_frequency as m3
from ..modules import m4_gabor as m4
from ..pipeline import run, region_overlay, validation_overlay
from ..shared import dataset
from . import groundtruth, metrics

LEVELS = ("Simple", "Medium", "Hard")

_ALTERED = re.compile(r"^(person\d+)_(\d+)_(simple|medium|hard)\.bmp$", re.I)
_REAL = re.compile(r"^(person\d+)_(\d+)\.bmp$", re.I)

# Percentile of the clean-block feature distribution placed at the
# well-defined boundary. At 10 per cent, nine in ten blocks of an undegraded
# print are admitted as well-defined.
BOUNDARY_PERCENTILE = 10


# ----------------------------------------------------------- sampling ---

def collect(root, per_level, seed=0):
    """Choose a random sample of altered images that have a clean twin."""
    rng = random.Random(seed)
    chosen = []
    for level in LEVELS:
        folder = os.path.join(root, "Altered", level)
        if not os.path.isdir(folder):
            continue
        candidates = []
        for name in sorted(os.listdir(folder)):
            match = _ALTERED.match(name)
            if not match or not dataset.is_in_scope(name):
                continue
            twin = os.path.join(root, "Real",
                                f"{match.group(1)}_{match.group(2)}.bmp")
            if os.path.exists(twin):
                candidates.append((os.path.join(folder, name), twin, level,
                                   match.group(1), match.group(2)))
        rng.shuffle(candidates)
        chosen.extend(candidates[:per_level])
    return chosen


def score_one(altered_path, clean_path, level, want_stages=False):
    """Enhance one image and score it against its clean twin."""
    altered = cv2.imread(altered_path, cv2.IMREAD_GRAYSCALE)
    clean = cv2.imread(clean_path, cv2.IMREAD_GRAYSCALE)
    if altered is None or clean is None:
        raise FileNotFoundError(altered_path)
    if clean.shape != altered.shape:
        clean = cv2.resize(clean, (altered.shape[1], altered.shape[0]))

    result = run(altered, DEFAULT_CONFIG, want_stages=want_stages)
    true_mask, true_ridges = groundtruth.for_level(clean, level)
    rotated = groundtruth.rotate(clean, groundtruth.LEVEL_ROTATION[level],
                                 border_value=255)
    return result, metrics.evaluate(result, true_mask, true_ridges, rotated)


# --------------------------------------------------------- experiment ---

def evaluate(root, per_level=40, seed=42, out_dir="outputs", verbose=True):
    """Score a random sample and write per-image and per-level results."""
    os.makedirs(out_dir, exist_ok=True)
    sample = collect(root, per_level, seed)
    if verbose:
        print(f"Evaluating {len(sample)} images "
              f"({per_level} per level, seed {seed})")

    rows = []
    for index, (altered, clean, level, person, impression) in \
            enumerate(sample, 1):
        try:
            _, scores = score_one(altered, clean, level)
        except Exception as error:              # keep the batch running
            print(f"  [{index}/{len(sample)}] FAILED "
                  f"{os.path.basename(altered)}: {error}")
            continue
        scores.update({"image": os.path.basename(altered), "level": level,
                       "person": person, "impression": impression})
        rows.append(scores)
        if verbose and index % 10 == 0:
            print(f"  [{index}/{len(sample)}] done")

    frame = pd.DataFrame(rows)
    per_image = os.path.join(out_dir, "evaluation_per_image.csv")
    frame.to_csv(per_image, index=False)

    numeric = [c for c in frame.columns
               if frame[c].dtype.kind in "fi" and c != "impression"]
    summary = frame.groupby("level")[numeric].mean().reindex(LEVELS)
    summary["images"] = frame.groupby("level").size().reindex(LEVELS)
    summary_path = os.path.join(out_dir, "evaluation_summary.csv")
    summary.to_csv(summary_path)

    if verbose:
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 40)
        print("\nPer-level means:")
        print(summary.round(3).to_string())
        print(f"\nWritten: {per_image}\n         {summary_path}")
    return summary


# ------------------------------------------------------------ figures ---

_LABEL_HEIGHT = 26
_PANEL = (210, 280)


def _panel(image, caption, size=_PANEL):
    """One captioned panel of a figure grid."""
    if image.ndim == 2:
        block = cv2.cvtColor(cv2.resize(image, size), cv2.COLOR_GRAY2BGR)
    else:
        block = cv2.resize(image, size)
    block = cv2.copyMakeBorder(block, 0, _LABEL_HEIGHT, 0, 0,
                               cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.rectangle(block, (0, size[1]), (size[0], size[1] + _LABEL_HEIGHT),
                  (60, 60, 60), -1)
    cv2.putText(block, caption[:34], (5, size[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(block, 2, 2, 2, 2, cv2.BORDER_CONSTANT,
                              value=(200, 200, 200))


def _grid(rows):
    return np.vstack([np.hstack(row) for row in rows])


def figures(root, out_dir="outputs", per_level=8, seed=7, verbose=True):
    """Write the before/after, stage, region and validation figures."""
    os.makedirs(out_dir, exist_ok=True)
    sample = collect(root, per_level, seed)

    by_level = {level: [] for level in LEVELS}
    region_rows, validation_rows = [], []
    stages_written = False

    for altered, clean_path, level, person, impression in sample:
        image = cv2.imread(altered, cv2.IMREAD_GRAYSCALE)
        want_stages = not stages_written
        result = run(image, DEFAULT_CONFIG, want_stages=want_stages)
        name = f"{person}_{impression}"
        by_level[level].append((name, result))

        if want_stages:
            panels = [_panel(result["input"], f"{name} {level} (input)")]
            panels += [_panel(image, title)
                       for title, image, _caption in result["stages"]]
            # Both outputs, since neither is derived from the other.
            panels += [_panel(result["enhanced"], "enhanced (greyscale)"),
                       _panel(result["binary"], "binary ridge map")]
            path = os.path.join(out_dir, "figure_pipeline_stages.png")
            cv2.imwrite(path, np.hstack(panels))
            if verbose:
                print("wrote", path)
            stages_written = True

        if len(region_rows) < 4:
            region_rows.append([
                _panel(result["input"], f"{name} {level} (input)"),
                _panel(result["preprocessed"], "denoised"),
                _panel(region_overlay(result), "region mask"),
                _panel(result["enhanced"], "enhanced"),
                _panel(result["binary"], "binary ridges")])
        if len(validation_rows) < 4:
            overlay, agreement = validation_overlay(result)
            validation_rows.append([
                _panel(result["input"], f"{name} {level} (input)"),
                _panel(result["binary"], "enhanced ridges"),
                _panel(overlay, f"validated {agreement:.0f}% supported")])

    for level, entries in by_level.items():
        if not entries:
            continue
        bands = []
        for start in range(0, len(entries), 4):
            block = entries[start:start + 4]
            top = [_panel(r["input"], f"{n} (input)") for n, r in block]
            bottom = [_panel(r["binary"], "binary ridge map")
                      for _, r in block]
            blank = np.full_like(top[0], 255)
            while len(top) < 4:
                top.append(blank)
                bottom.append(blank)
            bands.append(np.vstack([np.hstack(top), np.hstack(bottom)]))
        path = os.path.join(out_dir,
                            f"figure_before_after_{level.lower()}.png")
        cv2.imwrite(path, np.vstack(bands))
        if verbose:
            print("wrote", path)

    for name, rows in (("figure_region_mask.png", region_rows),
                       ("figure_validation.png", validation_rows)):
        path = os.path.join(out_dir, name)
        cv2.imwrite(path, _grid(rows))
        if verbose:
            print("wrote", path)


# ---------------------------------------------------------- calibration ---

def calibrate_regions(root, images=60, seed=0, verbose=True):
    """Derive the region-mask boundaries from clean reference images.

    Hong, Wan and Jain (1998, section 2.6) label recoverable and unrecoverable
    regions by hand and classify new blocks with a one-nearest-neighbour rule
    over clustered prototypes. No hand-labelled set exists here, so the
    boundaries are calibrated against the clean Real images instead: a block
    inside the print of an undegraded capture is, by construction, a block
    whose ridge structure is intact. Each boundary is placed at a low
    percentile of that distribution.
    """
    folder = os.path.join(root, "Real")
    names = [n for n in sorted(os.listdir(folder))
             if _REAL.match(n) and dataset.is_in_scope(n)]
    random.Random(seed).shuffle(names)

    amplitudes, coherences = [], []
    for name in names[:images]:
        clean = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
        if clean is None:
            continue
        pre = m1.run(clean)
        field = m2.run(pre["normalised"])
        freq = m3.run(pre["normalised"], field["orientation_blocks"])

        blocks_y, blocks_x = field["coherence_blocks"].shape
        inside = m4.block_mean(groundtruth.print_mask(clean),
                               blocks_y, blocks_x) > 127
        inside &= freq["valid"]        # only directly measured blocks
        amplitudes.append(freq["amplitude"][inside])
        coherences.append(field["coherence_blocks"][inside])

    amplitude = np.concatenate(amplitudes)
    coherence = np.concatenate(coherences)
    result = {
        "blocks": int(amplitude.size),
        "amplitude": float(np.percentile(amplitude, BOUNDARY_PERCENTILE)),
        "coherence": float(np.percentile(coherence, BOUNDARY_PERCENTILE)),
        "unrecoverable": float(np.percentile(amplitude, 5)),
    }
    if verbose:
        print(f"Blocks sampled from clean prints: {result['blocks']}")
        for label, values in (("amplitude", amplitude),
                              ("coherence", coherence)):
            p = np.percentile(values, [5, 10, 25, 50, 75])
            print(f"  {label:10s} p5={p[0]:.3f} p10={p[1]:.3f} "
                  f"p25={p[2]:.3f} median={p[3]:.3f} p75={p[4]:.3f}")
        print(f"\nBoundaries at the {BOUNDARY_PERCENTILE}th percentile:")
        print(f"  WELL_DEFINED_AMPLITUDE  = {result['amplitude']:.1f}")
        print(f"  WELL_DEFINED_COHERENCE  = {result['coherence']:.2f}")
        print(f"  UNRECOVERABLE_AMPLITUDE = {result['unrecoverable']:.1f} "
              "(5th percentile)")
        print(f"\nCurrently in modules/m4_gabor.py: "
              f"{m4.WELL_DEFINED_AMPLITUDE}, {m4.WELL_DEFINED_COHERENCE}, "
              f"{m4.UNRECOVERABLE_AMPLITUDE}")
    return result
