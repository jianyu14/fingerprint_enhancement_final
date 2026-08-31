# Fingerprint Enhancement System (Mode B)

An end-to-end system that restores ridge clarity in noise-degraded fingerprint
images, built on the orientation-field and ridge-frequency Gabor method of
Hong, Wan and Jain (1998). Four member-owned modules are integrated into one
working application with a desktop interface, batch processing, PDF reporting
and a measured evaluation against ground truth.

BMDS2133 Image Processing, Tunku Abdul Rahman University of Management and
Technology.

![Before and after, Hard noise level](fes/outputs/figure_before_after_hard.png)

*Input (top of each pair) and enhanced binary ridge map (below), at the Hard
noise level: dense impulse noise plus a 10 degree rotation.*

## Repository layout

Everything is reached through `run.py`. There is one entry point, not several.

    run.py                   the only thing you run
    requirements.txt
    fes/
      cli.py                 every command, in one place
      pipeline.py            team integration: chains M1 to M4
      config.py              calibration and detection settings
      modules/               INDIVIDUAL CONTRIBUTION - one file per member
        m1_preprocess.py     M1  denoising and normalisation
        m2_orientation.py    M2  ridge orientation field
        m3_frequency.py      M3  ridge frequency image
        m4_gabor.py          M4  region mask and Gabor filtering
      shared/                SHARED CORE REQUIREMENTS
        calibration.py       spatial scaling and physical pixel size
        detection.py         contour, bounding box and ridge objects
        dataset.py           image loading and clean-twin lookup
      evaluation/
        groundtruth.py       ground truth recovered from the clean twin
        metrics.py           the measures reported below
        experiments.py       evaluation, figures and calibration runs
      reporting/
        report.py            PDF export
        flowchart.py         methodology flowchart
      ui/
        desktop.py           the application window
        video.py             per-frame video processing
      docs/                  the generated flowchart
      outputs/               result figures and measured result tables

Stage-specific parameters live with the stage that uses them, next to the
reasoning and the measurements that justify them, rather than in a single
configuration object threaded through every function.

## Pipeline (four member-owned modules)

Stage order follows section 2.2 of the reference paper: normalise, orientation,
frequency, region mask, filter.

![System flowchart](fes/docs/flowchart.png)

Each module is a predefined process in the system chart, because each is a
self-contained algorithm that runs start to finish on its own; opening them up
there would bury the flow that actually branches under three dozen steps that
never do. Their internals are drawn separately, in
`fes/docs/flowchart_m1.svg` through `flowchart_m4.svg`.

- **M1 `m1_preprocess`** - detects the black padding left by a rotation;
  removes impulse noise with a *switching* median that repairs only the
  corrupted pixels; removes residual Gaussian noise with non-local means whose
  strength is set from a measured noise estimate; contrast-stretches over the
  valid region; normalises to the paper's mean and variance (M0 = 100,
  VAR0 = 100).
- **M2 `m2_orientation`** - ridge orientation field by the block
  least-mean-square estimator (w = 16), smoothed in the doubled-angle vector
  domain with a 5 x 5 filter *at block level*, which preserves the curvature
  around cores and deltas.
- **M3 `m3_frequency`** - ridge frequency image from the x-signature of a
  32 x 16 oriented window per block, with blocks outside the physically valid
  range marked invalid and then filled by the paper's iterative Gaussian
  interpolation, followed by a 7 x 7 low-pass filter.
- **M4 `m4_gabor`** - block segmentation of the print; the three-region
  classification (well-defined, recoverable, unrecoverable) with the paper's
  rejection rule; and a Gabor bank tuned to BOTH the local orientation and the
  local ridge frequency, applied only where ridge structure can be recovered.

Integration: `fes/pipeline.py` chains the four modules and returns every
intermediate product that the interface, the report and the evaluation use.

## The two outputs

The system produces two results, and neither is a later stage of the other -
both are read from the same Gabor filter response:

1. **Enhanced greyscale.** This is the enhancement itself, in the sense of
   equation 26 of the reference paper: the Gabor-filtered image with
   unrecoverable areas set to white. It is what the topic means by improving
   the quality of a degraded image for matching, and it is what the PSNR and
   SSIM figures below are measured on.
2. **Binary ridge map.** The sign of the same filter response, cleaned of
   specks. It is what the topic means by isolating ridge structures for
   feature analysis: the ridge-agreement scores, the ridge-object detection
   and the validation overlay are all computed from it.

The interface shows both beside the input, and both are written by
`Save results` and by `run.py enhance`.

## Shared core requirements

- **Preprocessing** - M1 (`fes/modules/m1_preprocess.py`).
- **Image calibration** - `fes/shared/calibration.py`. Uniform scaling onto a
  common grid with the shorter side padded, so aspect ratio is preserved, plus
  the physical pixel size so measurements are reported in millimetres.
- **Object detection** - `fes/shared/detection.py`. Print contour and bounding
  box taken from the region mask the pipeline produced, and per-ridge contours,
  boxes and shape properties from the binary ridge map.
- **Data analysis dashboard** - the Dashboard tab: input statistics,
  calibration, ridge structure, region-mask breakdown, object detection, and
  the ground-truth scores when a clean reference twin is available.

## Extra efforts

- **PDF reporting** - `fes/reporting/report.py`; the "Export PDF" button in
  the interface, `run.py enhance --pdf` for a single image, and a contact
  sheet for a batch. The report is progressive rather than a dump of images:
  input beside result with the readings and what each one means, then the
  process one stage at a time with the numbers that stage measured, then the
  region classification, the faithfulness check, and the settings used.
- **Video processing** - `fes/ui/video.py` and the Video tab. A camera index
  or a video file is ingested as a genuine stream and enhanced frame by frame;
  a folder of stills can be assembled into a clip as a labelled fallback for
  demonstrating the feature where no camera is available. The measured frame
  rate is drawn on every frame - see the note on throughput below.
- **Adjustable parameters** - the Gabor kernel size and envelope width, block
  size, denoising strength, boundary growth and the unrecoverable threshold
  are exposed as controls in the interface. Moving one re-runs the pipeline so
  its effect on the result is visible immediately, and the settings used are
  recorded in the exported report.
- **Bulk ingestion** - "Select folder" in the interface, and
  `run.py enhance --folder`.
- **Ridge validation overlay** - shown in the workspace under "Is the result
  faithful?", and on its own page of the exported report. Enhanced ridges are drawn
  over the input in green where they follow a genuine ridge and red where they
  do not, with a supported percentage. When the clean reference twin of the
  print is available the comparison is made against that instead, and the
  precision, recall and segmentation scores are reported.
- **Measured evaluation against ground truth** - the `fes/evaluation` package,
  described below.

## Results

Measured over 120 images, 40 randomly sampled from each noise level
(`python run.py evaluate --root <dataset> --per-level 40 --seed 42`):

| Measure | Simple | Medium | Hard |
|---|---|---|---|
| Segmentation IoU | 0.901 | 0.914 | 0.896 |
| Background leaked into the mask | 3.7% | 3.1% | 6.6% |
| Print area cut out of the mask | 6.8% | 5.9% | 4.7% |
| Ridge precision (enhanced ridges that are genuine) | 0.871 | 0.891 | 0.841 |
| Ridge recall (genuine ridges recovered) | 0.952 | 0.954 | 0.922 |
| Ridge F1 | 0.908 | 0.919 | 0.875 |
| PSNR / SSIM against the clean twin | 13.8 / 0.661 | 14.2 / 0.698 | 12.7 / 0.622 |

`fes/outputs/table_previous_vs_current.csv` compares these against the earlier
version of this pipeline on an identical sample. The largest gains are on the
Hard level, where segmentation IoU rises from 0.635 to 0.892 and ridge F1 from
0.675 to 0.871.

The three-region classification, which decides where enhancement is applied at
all - green well-defined, orange recoverable, dark unrecoverable:

![Three-region mask](fes/outputs/figure_region_mask.png)

Figures are produced by `python run.py figures`, and the methodology
flowchart by `python run.py flowchart`.

## Throughput

The full pipeline costs about **530 ms per 300 x 400 frame**, which is roughly
**2 frames per second**. That is useful for batch work but is **not real-time**,
and no claim of real-time performance is made. A fast mode processes a
reduced-resolution copy and reaches roughly **8 frames per second** at some
cost in fine ridge detail. The rate is measured at run time and drawn on each
frame, so it can be read off the output rather than taken on trust.

The single largest cost is the Gabor bank. The greyscale and binary outputs
are two readings of the same filter response, so it is evaluated once and
shared; evaluating it twice, as an earlier version did, cost 20 per cent of
the total run time for no benefit.

## What the result files contain

Three files in `fes/outputs`, all produced by `run.py evaluate` except the
last:

| File | Rows | What it is for |
|---|---|---|
| `evaluation_summary.csv` | 3 | the headline result table, one row per noise level |
| `evaluation_per_image.csv` | 120 | the score of every image, so the summary can be checked and the failures found |
| `table_previous_vs_current.csv` | 27 | this pipeline against the earlier version of itself, on one identical sample |

The summary is the mean of the per-image file grouped by level; nothing else
is stored, so the two cannot disagree. The per-image file is what makes the
summary auditable: it shows the spread behind each average, identifies which
prints fail and why, and demonstrates the sample was not chosen to flatter the
system. On the current run the ridge F1 ranges from 0.647 to 0.969 with a
median of 0.912, and 8 of the 120 images fall below 0.80 - all facts the
summary alone would hide.

Every column is measured against ground truth recovered from the clean twin of
the image being enhanced, never against the system's own opinion:

| Column | Meaning | Good value |
|---|---|---|
| `segmentation_iou` | overlap between the detected print region and the true one | high, 1.0 is perfect |
| `background_leak` | background wrongly included, as a fraction of print area | low; leaked background becomes invented ridges |
| `print_cut` | true print wrongly excluded, as a fraction of print area | low; cut print is lost evidence |
| `ridge_precision` | share of drawn ridges that lie on a true ridge | high; this is the fabrication check |
| `ridge_recall` | share of true ridges that were recovered | high; this is the lost-detail check |
| `ridge_f1` | the balance of the two | high; the single headline number |
| `coverage_error` | enhanced ridge area against true ridge area | near 0; positive means the ridges are drawn thicker than they are |
| `psnr`, `ssim` | enhanced greyscale against the clean twin, inside the print | higher |
| `wavelength_px` | measured ridge spacing | ~7-9 px for this capture resolution |
| `well_defined_pct` | share of the print with intact ridge structure | higher |
| `print_coverage_pct` | share of the frame identified as print | describes the image, not the quality |

Precision and recall are deliberately measured over different areas: precision
over the region the system claims to have enhanced, recall over the whole true
print. Measuring both over the claimed region would let the system raise both
scores simply by declaring more of the print unrecoverable, which is the one
way it could cheat this test.

## Evaluation method

Each altered image has a clean twin in `Real/`. The alterations were measured
rather than assumed: Simple adds Gaussian noise only and is pixel-aligned with
its twin; Medium adds noise and a rotation of exactly 5 degrees; Hard adds
dense impulse noise and a rotation of exactly 10 degrees. Because the rotation
is a known constant, the twin can be rotated to match and used as
pixel-accurate ground truth at **all three levels**, not only the unrotated
one.

Ridge precision is measured over the region the system claims to have
enhanced; ridge recall is measured over the whole true print, so declaring
part of the print unrecoverable is charged for rather than being free. The
ground-truth print mask and ridge map are derived from the clean twin by a
deliberately different and simpler method than the one under test, so the
system is not being marked against itself.

## Scope

The system targets **noise-degraded** prints, which in this dataset are
person01 to person14. person15 onward are the untouched, much smaller source
images carrying structural damage - obliteration, central rotation and Z-cut -
where ridge information has been physically removed rather than obscured. That
is a reconstruction problem, not an enhancement problem, and it is outside the
stated scope; those images are skipped by default and the interface says so
when it skips them.

## Limitations

- The enhanced print does not always reproduce the exact outline of the
  original. A median of 4.4 per cent of the print area is cut out of the mask
  at the faint periphery, where ridge evidence genuinely fades; 17 of the 120
  evaluated images lose more than 10 per cent, and the worst loses 38 per
  cent. Enlarging the mask to recover that area was tested by sweeping the
  boundary-growth parameter and admitted more background than it recovered
  print, so the conservative setting was kept. This is the main remaining
  weakness of the system.
- Ridge coverage runs 16 to 19 per cent above ground truth, so the enhanced
  ridges are slightly thicker than the true ones. This is inherent to Gabor
  reconstruction at a fixed envelope width and does not merge separate ridges,
  which the coverage measure would show as a much larger error.
- Areas where the ridge signal has been destroyed are classified
  unrecoverable and left blank rather than filled in. This is deliberate:
  there is no evidence there to restore, and inventing ridges would be worse
  than declaring the gap. Only contiguous areas large enough to be real are
  blanked - a scar or crease a few pixels across is carried through by the
  interpolated orientation and frequency instead of being punched out.
- Scars and creases in the original capture remain visible as disturbances in
  the ridge flow. They are genuine features of the print, not noise.

## Run

Install the dependencies once, from the folder containing `run.py`:

    python -m pip install -r requirements.txt

Then open the application:

    python run.py

That is the normal way to use the system. Everything else is a subcommand of
the same entry point:

    python run.py --help                                 list every command
    python run.py enhance --image print.bmp --pdf        enhance one image
    python run.py enhance --folder images/ --out outputs enhance a folder
    python run.py evaluate --root <dataset>              score against ground truth
    python run.py figures  --root <dataset>              regenerate the figures
    python run.py calibrate --root <dataset>             re-derive the boundaries
    python run.py flowchart                              regenerate the flowchart
    python run.py video --source <folder or video>       per-frame processing

`python -m fes` is equivalent to `python run.py`.

The dataset is not included in this repository. `<dataset>` is the folder
holding `Real/` and `Altered/Simple`, `Altered/Medium`, `Altered/Hard`.

## Attribution and disclosure

- Method: L. Hong, Y. Wan and A. Jain, "Fingerprint Image Enhancement:
  Algorithm and Performance Evaluation", *IEEE Transactions on Pattern
  Analysis and Machine Intelligence*, 20(8), 1998, pp. 777-789. The
  normalisation (section 2.3), orientation estimation (2.4), ridge frequency
  estimation and interpolation (2.5), region mask (2.6) and Gabor filtering
  (2.7) all follow this paper, including its parameter values: w = 16,
  wF = 5, oriented window 32 x 16, valid frequency range [1/25, 1/3] at
  500 dpi, interpolation kernel 7 x 7 with variance 9, low-pass 7 x 7,
  Gabor space constants dx = dy = 4.0 with wg = 11, and rejection below 40 per
  cent recoverable.
- Deviation from the paper, stated explicitly: section 2.6 classifies blocks
  with a one-nearest-neighbour rule over six prototypes clustered from 2,000
  hand-labelled patterns. No hand-labelled set exists here, so per-feature
  boundaries were calibrated instead against 13,690 in-print blocks taken from
  60 clean images of this dataset
  (`python run.py calibrate`).
- No third-party fingerprint library is used. The system is built on OpenCV,
  NumPy, SciPy, scikit-image, Pillow, matplotlib and pandas only; every stage
  of the method is implemented in this codebase.
- No deep learning is used. The problem here is noise degradation, which the
  classical method addresses directly, and no domain-matched training data is
  available for this dataset.
- AI assistance was used during development and is disclosed in accordance
  with the assignment's AI usage policy.
