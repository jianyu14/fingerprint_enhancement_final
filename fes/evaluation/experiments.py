# Evaluation - the experiments that produce the reported results.
"""Batch evaluation, quality ranking and figure generation over FVC data.

    python run.py evaluate --root <FVC folder> --database DB1_B
    python run.py rank     --root <FVC folder> --database DB1_B
    python run.py figures  --root <FVC folder> --database DB1_B

Every image is measured twice, once as captured and once after enhancement,
using the no-reference metrics in ``fes.evaluation.quality``. There is no
clean reference in the FVC databases, so no full-reference measure - PSNR,
SSIM, MSE or anything scored against a ground-truth mask - is computed
anywhere in this system.

Grouping without invented labels
--------------------------------
FVC publishes no difficulty labels, and none are invented here. Where a
grouping is wanted, ``rank_by_quality`` sorts the images by a MEASURED score
and cuts them into three equal groups. The score is the NFIQ 2.0 value when
that tool is installed, and the measured orientation coherence of the captured
image otherwise; the output always states which was used, so a table of
results can never be misread as coming from a published label.
"""

import os

import cv2
import numpy as np
import pandas as pd

from ..config import DEFAULT_CONFIG
from ..pipeline import run_file, region_overlay, validation_overlay
from ..shared import dataset
from . import external, quality

# The three groups produced by the quality ranking. These are OUR OWN
# measured bands, not labels from the dataset, and are named so that they
# cannot be mistaken for one.
QUALITY_GROUPS = ("lower third", "middle third", "upper third")


def foreground_mask(image, cfg=None):
    """Segment the print without running the expensive filtering stage.

    Quality must be measured over the print rather than the whole frame,
    otherwise an image is judged partly on how much empty sensor surrounds
    it. This runs the pipeline as far as the segmentation and stops, which is
    the same mask the full run would use at a fraction of the cost.
    """
    from ..modules import m1_preprocess as m1
    from ..modules import m2_orientation as m2
    from ..modules import m3_frequency as m3
    from ..modules import m4_gabor as m4

    tune = (cfg or DEFAULT_CONFIG).tunables
    pre = m1.run(image, tune.denoise_strength)
    field = m2.run(pre["normalised"], tune.block_size)
    freq = m3.run(pre["normalised"], field["orientation_blocks"],
                  field["block"])
    return m4.segment(pre["image"], freq["amplitude"], pre["valid"],
                      field["block"], tune.segment_grow)


# ----------------------------------------------------------- measurement ---

def score_one(path, cfg=None, with_external=False):
    """Enhance one image and measure its quality before and after.

    The foreground mask the pipeline produced is used for both measurements,
    so the before and after values describe the same territory.
    """
    result = run_file(path, cfg or DEFAULT_CONFIG)
    row = quality.before_after(result["input"], result["enhanced"],
                               result["mask"])
    if with_external:
        row.update(external.before_after(result["input"], result["enhanced"]))

    info = dataset.parse_image_name(path)
    row.update({
        "image": os.path.basename(path),
        "database": info.get("database", ""),
        "subject": info.get("subject", ""),
        "impression": info.get("impression", ""),
        "ridge_spacing_px": result["wavelength"],
        "print_coverage_pct": result["region_stats"]["print_coverage_pct"],
        "well_defined_pct": result["region_stats"]["well_defined_pct"],
    })
    return result, row


def evaluate(root, databases=None, limit=None, out_dir="outputs",
             with_external=False, verbose=True):
    """Measure every image, and write per-image and summary CSVs."""
    os.makedirs(out_dir, exist_ok=True)
    paths = dataset.collect(root, databases)
    if limit:
        paths = paths[:limit]
    if not paths:
        raise SystemExit(f"No images found under {root}")

    if verbose:
        print(f"Evaluating {len(paths)} images from "
              f"{', '.join(databases or dataset.list_databases(root))}")
        print("Optional external tools:")
        external.report_availability()
        print()

    rows = []
    for index, path in enumerate(paths, 1):
        try:
            _result, row = score_one(path, with_external=with_external)
        except Exception as error:            # keep the batch running
            print(f"  [{index}/{len(paths)}] FAILED "
                  f"{os.path.basename(path)}: {error}")
            continue
        rows.append(row)
        if verbose and index % 10 == 0:
            print(f"  [{index}/{len(paths)}] done")

    frame = pd.DataFrame(rows)
    per_image = os.path.join(out_dir, "quality_per_image.csv")
    frame.to_csv(per_image, index=False)

    summary = _summarise(frame)
    summary_path = os.path.join(out_dir, "quality_summary.csv")
    summary.to_csv(summary_path, index=False)

    if verbose:
        _print_summary(summary)
        print(f"\nWritten: {per_image}\n         {summary_path}")
    return frame, summary


def _summarise(frame):
    """Mean before, mean after and mean change, one row per metric."""
    rows = []
    described = quality.describe()
    for name in quality.METRICS:
        before, after = f"{name}_before", f"{name}_after"
        if before not in frame:
            continue
        label, direction = described[name]
        rows.append({
            "metric": name,
            "description": label,
            "direction": direction,
            "mean_before": frame[before].mean(),
            "mean_after": frame[after].mean(),
            "mean_delta": frame[f"{name}_delta"].mean(),
            "improved_pct": 100.0 * (frame[f"{name}_delta"] > 0).mean(),
            "images": int(frame[before].notna().sum()),
        })
    for name, direction in external.DIRECTION.items():
        stem = "minutiae" if name == "minutiae_count" else name
        before, after = f"{stem}_before", f"{stem}_after"
        if before not in frame:
            continue
        rows.append({
            "metric": stem,
            "description": ("NFIQ 2.0 (ISO/IEC 29794-4)" if stem == "nfiq2"
                            else "MINDTCT minutiae count (NBIS)"),
            "direction": direction,
            "mean_before": frame[before].mean(),
            "mean_after": frame[after].mean(),
            "mean_delta": frame[f"{stem}_delta"].mean()
            if f"{stem}_delta" in frame else float("nan"),
            "improved_pct": 100.0 * (frame[f"{stem}_delta"] > 0).mean()
            if f"{stem}_delta" in frame else float("nan"),
            "images": int(frame[before].notna().sum()),
        })
    return pd.DataFrame(rows)


def _print_summary(summary):
    print("No-reference quality, before and after enhancement:\n")
    header = (f"  {'metric':<22}{'direction':<22}{'before':>9}"
              f"{'after':>9}{'change':>9}{'improved':>10}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for _index, row in summary.iterrows():
        print(f"  {row['metric']:<22}{row['direction']:<22}"
              f"{row['mean_before']:>9.3f}{row['mean_after']:>9.3f}"
              f"{row['mean_delta']:>+9.3f}{row['improved_pct']:>9.0f}%")


# -------------------------------------------------------------- ranking ---

def rank_by_quality(root, databases=None, limit=None, out_dir="outputs",
                    verbose=True):
    """Rank images by a measured quality score and cut into three groups.

    Returns the ranking, lowest quality first, so the worst captures can be
    picked out for worked examples. The measure used is named in the output
    and in the CSV, because these groups are measured, not published labels.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = dataset.collect(root, databases)
    if limit:
        paths = paths[:limit]
    if not paths:
        raise SystemExit(f"No images found under {root}")

    use_nfiq = external.available()["nfiq2"]
    measure = ("NFIQ 2.0 (ISO/IEC 29794-4)" if use_nfiq
               else "orientation coherence of the captured image "
                    "(Bazen & Gerez 2002)")
    if verbose:
        print(f"Ranking {len(paths)} images by {measure}")

    rows = []
    for index, path in enumerate(paths, 1):
        image = dataset.read_raw(path)
        if use_nfiq:
            score = external.nfiq2_score(image)
            if score is None:
                score = 100.0 * quality.orientation_coherence(
                    image, foreground_mask(image))
        else:
            # Measured over the segmented print, not the whole frame, so the
            # ranking reflects ridge quality rather than how much empty
            # sensor surrounds the finger.
            score = quality.orientation_coherence(image,
                                                  foreground_mask(image))
        info = dataset.parse_image_name(path)
        rows.append({"image": os.path.basename(path),
                     "database": info.get("database", ""),
                     "subject": info.get("subject", ""),
                     "impression": info.get("impression", ""),
                     "quality_score": score,
                     "measure_used": measure,
                     "path": path})
        if verbose and index % 20 == 0:
            print(f"  [{index}/{len(paths)}] measured")

    frame = pd.DataFrame(rows).sort_values("quality_score").reset_index(
        drop=True)
    # Equal-sized tertiles of the measured score. Named as thirds so they
    # cannot be read as difficulty labels supplied with the dataset.
    frame["quality_group"] = pd.qcut(
        frame["quality_score"].rank(method="first"), 3,
        labels=list(QUALITY_GROUPS))

    path = os.path.join(out_dir, "quality_ranking.csv")
    frame.to_csv(path, index=False)
    if verbose:
        print(f"\nGrouping measure: {measure}")
        print("Groups are measured tertiles, NOT labels supplied with the "
              "dataset.\n")
        print("  Ten lowest-quality images (best candidates for worked "
              "examples):")
        for _i, row in frame.head(10).iterrows():
            print(f"    {row['image']:<14} {row['database']:<8} "
                  f"score {row['quality_score']:.4f}")
        print(f"\nWritten: {path}")
    return frame


# -------------------------------------------------------------- figures ---

_LABEL_HEIGHT = 26
_PANEL = (210, 280)


def _panel(image, caption, size=_PANEL):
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


def figures(root, databases=None, out_dir="outputs", count=8, verbose=True):
    """Write the before/after, stage, region and validation figures."""
    os.makedirs(out_dir, exist_ok=True)
    paths = dataset.collect(root, databases)[:count]
    if not paths:
        raise SystemExit(f"No images found under {root}")

    entries, region_rows, validation_rows = [], [], []
    stages_written = False
    for path in paths:
        result = run_file(path, DEFAULT_CONFIG,
                          want_stages=not stages_written)
        name = os.path.splitext(os.path.basename(path))[0]
        entries.append((name, result))

        if not stages_written:
            panels = [_panel(result["input"], f"{name} (input)")]
            panels += [_panel(image, title)
                       for title, image, _caption in result["stages"]]
            panels += [_panel(result["enhanced"], "enhanced (greyscale)"),
                       _panel(result["binary"], "binary ridge map")]
            target = os.path.join(out_dir, "figure_pipeline_stages.png")
            cv2.imwrite(target, np.hstack(panels))
            if verbose:
                print("wrote", target)
            stages_written = True

        if len(region_rows) < 4:
            region_rows.append([
                _panel(result["input"], f"{name} (input)"),
                _panel(result["preprocessed"], "denoised"),
                _panel(region_overlay(result), "region mask"),
                _panel(result["enhanced"], "enhanced"),
                _panel(result["binary"], "binary ridges")])
        if len(validation_rows) < 4:
            overlay, agreement = validation_overlay(result)
            validation_rows.append([
                _panel(result["input"], f"{name} (input)"),
                _panel(result["binary"], "enhanced ridges"),
                _panel(overlay, f"validated {agreement:.0f}% supported")])

    bands = []
    for start in range(0, len(entries), 4):
        block = entries[start:start + 4]
        top = [_panel(r["input"], f"{n} (input)") for n, r in block]
        bottom = [_panel(r["binary"], "binary ridge map") for _, r in block]
        blank = np.full_like(top[0], 255)
        while len(top) < 4:
            top.append(blank)
            bottom.append(blank)
        bands.append(np.vstack([np.hstack(top), np.hstack(bottom)]))
    target = os.path.join(out_dir, "figure_before_after.png")
    cv2.imwrite(target, np.vstack(bands))
    if verbose:
        print("wrote", target)

    for name, rows in (("figure_region_mask.png", region_rows),
                       ("figure_validation.png", validation_rows)):
        target = os.path.join(out_dir, name)
        cv2.imwrite(target, np.vstack([np.hstack(row) for row in rows]))
        if verbose:
            print("wrote", target)


# ---------------------------------------------------------- calibration ---

def calibrate_regions(root, databases=None, images=40, verbose=True):
    """Report the x-signature feature distribution over captured images.

    The region-mask boundaries were originally derived from a paired dataset
    where undegraded images were available. FVC has no such images, so this
    reports the distribution over the captures themselves; the boundaries are
    a judgement about where usable ridge structure begins and should be set
    with the distribution in view rather than read off it mechanically.
    """
    from ..modules import m1_preprocess as m1
    from ..modules import m2_orientation as m2
    from ..modules import m3_frequency as m3
    from ..modules import m4_gabor as m4

    paths = dataset.collect(root, databases)[:images]
    amplitudes, coherences = [], []
    for path in paths:
        image = dataset.read_raw(path)
        pre = m1.run(image)
        field = m2.run(pre["normalised"])
        freq = m3.run(pre["normalised"], field["orientation_blocks"])
        mask = m4.segment(pre["image"], freq["amplitude"], pre["valid"],
                          field["block"])
        blocks_y, blocks_x = field["coherence_blocks"].shape
        inside = m4.block_mean(mask, blocks_y, blocks_x) > 127
        inside &= freq["valid"]
        amplitudes.append(freq["amplitude"][inside])
        coherences.append(field["coherence_blocks"][inside])

    amplitude = np.concatenate(amplitudes)
    coherence = np.concatenate(coherences)
    if verbose:
        print(f"Blocks sampled from {len(paths)} captured images: "
              f"{amplitude.size}")
        for label, values in (("amplitude", amplitude),
                              ("coherence", coherence)):
            p = np.percentile(values, [5, 10, 25, 50, 75])
            print(f"  {label:10s} p5={p[0]:.3f} p10={p[1]:.3f} "
                  f"p25={p[2]:.3f} median={p[3]:.3f} p75={p[4]:.3f}")
        print(f"\nCurrently in modules/m4_gabor.py: "
              f"{m4.WELL_DEFINED_AMPLITUDE}, {m4.WELL_DEFINED_COHERENCE}, "
              f"{m4.UNRECOVERABLE_AMPLITUDE}")
    return {"amplitude": amplitude, "coherence": coherence}
