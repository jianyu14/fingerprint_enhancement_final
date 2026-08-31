# Evaluation - calibration of the region-mask decision boundaries.
"""Derives the well-defined/recoverable boundaries used by the region mask.

Hong, Wan and Jain (1998, section 2.6) label recoverable and unrecoverable
regions by hand on a set of typical prints, cluster the resulting x-signature
feature vectors, and classify new blocks with a one-nearest-neighbour rule
over the cluster prototypes. No such hand-labelled set exists here, so the
boundaries are instead calibrated against the clean Real images of this
dataset, which stand in for the "well-defined region" class: a block lying
inside the print of an undegraded capture is, by construction, a block whose
ridge structure is intact.

The boundary for each feature is placed at a low percentile of its
distribution over those blocks, so that the large majority of genuinely intact
blocks are admitted as well-defined while degraded blocks fall below.

    python -m evaluation.calibrate_regions --root <dataset> --images 60

This difference from the paper is deliberate and is recorded here rather than
left implicit: the classifier is a per-feature threshold calibrated on clean
data, not the paper's clustered 1NN classifier over hand-labelled data.
"""

import argparse
import os
import random
import re

import cv2
import numpy as np

from evaluation import groundtruth
from m1_preprocess import preprocess as m1
from m2_orientation import orientation as m2
from m3_frequency import frequency as m3
from m4_gabor import gabor as m4

# Percentile of the clean-block distribution placed at the boundary. At 10 per
# cent, nine in ten blocks of an undegraded print are admitted as well-defined.
BOUNDARY_PERCENTILE = 10

_REAL = re.compile(r"^(person\d+)_(\d+)\.bmp$", re.I)
MAX_PERSON = 14


def collect_features(root, count, seed=0):
    """Amplitude and coherence of every in-print block of clean images."""
    folder = os.path.join(root, "Real")
    names = [n for n in sorted(os.listdir(folder))
             if _REAL.match(n)
             and int(re.search(r"\d+", _REAL.match(n).group(1)).group())
             <= MAX_PERSON]
    random.Random(seed).shuffle(names)

    amplitudes, coherences = [], []
    for name in names[:count]:
        clean = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
        if clean is None:
            continue
        pre = m1.run(clean)
        field = m2.run(pre["normalised"])
        freq = m3.run(pre["normalised"], field["orientation_blocks"])

        blocks_y, blocks_x = field["coherence_blocks"].shape
        true_mask = groundtruth.print_mask(clean)
        inside = m4._block_mean(true_mask, blocks_y, blocks_x) > 127
        inside &= freq["valid"]        # only blocks with a direct measurement

        amplitudes.append(freq["amplitude"][inside])
        coherences.append(field["coherence_blocks"][inside])

    return np.concatenate(amplitudes), np.concatenate(coherences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--images", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    amplitude, coherence = collect_features(args.root, args.images, args.seed)
    print(f"Blocks sampled from clean prints: {amplitude.size}")
    for name, values in (("amplitude", amplitude), ("coherence", coherence)):
        percentiles = np.percentile(values, [5, 10, 25, 50, 75])
        print(f"  {name:10s} p5={percentiles[0]:.3f} p10={percentiles[1]:.3f} "
              f"p25={percentiles[2]:.3f} median={percentiles[3]:.3f} "
              f"p75={percentiles[4]:.3f}")

    print(f"\nBoundaries at the {BOUNDARY_PERCENTILE}th percentile:")
    print(f"  WELL_DEFINED_AMPLITUDE = "
          f"{np.percentile(amplitude, BOUNDARY_PERCENTILE):.1f}")
    print(f"  WELL_DEFINED_COHERENCE = "
          f"{np.percentile(coherence, BOUNDARY_PERCENTILE):.2f}")
    print(f"\nCurrently in m4_gabor.gabor: "
          f"{m4.WELL_DEFINED_AMPLITUDE}, {m4.WELL_DEFINED_COHERENCE}")


if __name__ == "__main__":
    main()
