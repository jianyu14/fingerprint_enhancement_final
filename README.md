# Fingerprint Enhancement System (Mode B)

An end-to-end system that restores ridge clarity in degraded fingerprint
images, built on the orientation-field and ridge-frequency Gabor method of
Hong, Wan and Jain (1998). Four member-owned modules are integrated into one
working application with a desktop interface, batch processing, PDF reporting
and a measured no-reference quality evaluation.

The system is evaluated on the **FVC** fingerprint databases (FVC2000,
FVC2002, FVC2004 - there is no FVC2001 or FVC2003). These are real live-scan
captures, so no image has a clean counterpart and **no full-reference metric
is used anywhere**: PSNR, SSIM and MSE are not applicable and are not
implemented. Quality is measured with no-reference metrics computed on each
image before and after enhancement.

BMDS2133 Image Processing, Tunku Abdul Rahman University of Management and
Technology.

![Before and after, FVC2004 DB1](fes/outputs/figure_before_after.png)

*Input (top of each pair) and enhanced binary ridge map (below), FVC2004 DB1
set B - real optical captures, used exactly as distributed.*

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
        dataset.py           FVC database loading
      evaluation/
        quality.py           no-reference quality metrics
        external.py          optional NFIQ 2.0 and MINDTCT hooks
        experiments.py       evaluation, ranking, figures
      reporting/
        report.py            PDF export
        flowchart.py         methodology flowchart
      ui/
        desktop.py           the application window
      docs/                  flowchart, chapter figures, report chapters
      outputs/               result figures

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

- **M1 `m1_preprocess`** - detects dead sensor borders;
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
   the quality of a degraded image for matching, and it is what the Gabor-response
   quality is measured on.
2. **Binary ridge map.** The sign of the same filter response, cleaned of
   specks. It is what the topic means by isolating ridge structures for
   feature analysis: the ridge-object detection and the validation overlay
   are both computed from it.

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
  the no-reference quality measured before and after enhancement.

## Extra efforts

- **PDF reporting** - `fes/reporting/report.py`; the "Export PDF" button in
  the interface, `run.py enhance --pdf` for a single image, and a contact
  sheet for a batch. The report is progressive rather than a dump of images:
  input beside result with the readings and what each one means, then the
  process one stage at a time with the numbers that stage measured, then the
  region classification, the faithfulness check, and the settings used.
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
  do not, with a supported percentage. No comparison against a clean
  reference is possible or attempted: a live-scan capture has no undegraded
  counterpart, so the check is made against the capture itself.
- **No-reference quality evaluation** - the `fes/evaluation` package,
  described below, plus optional NFIQ 2.0 and MINDTCT hooks.

## Results

Measured over all 80 images of FVC2004 DB1 set B
(`python run.py evaluate --root <FVC2004> --database DB1_B`). Every value is a
no-reference measure computed on the same image before and after enhancement:

| Measure | Direction | Before | After | Change | Improved |
|---|---|---|---|---|---|
| Orientation Certainty Level | higher better | 0.810 | 0.958 | +0.148 | 100% |
| Orientation coherence | higher better | 0.704 | 0.925 | +0.221 | 100% |
| Gabor-response quality | higher better | 431.0 | 638.6 | +207.5 | 100% |
| Valid ridge area (%) | higher better | 76.3 | 90.2 | +13.9 | 96% |

Every metric improves on essentially every image, and none of them requires a
reference: each is a property of the image itself.

These four are published measures with citations, listed under Evaluation
method below. The ridge-support percentage reported by the validation overlay
is a separate check defined for this project, not a standard index: it asks
whether the ridges drawn were present in the capture, which no measure
computed on the output alone can answer. The report chapters in `fes/docs`
analyse twelve selected images in detail; the table above is the whole-database
run of the tool.

Figures are produced by `python run.py figures`, and the methodology flowchart
by `python run.py flowchart`.

## What the result files contain

`run.py evaluate` and `run.py rank` write these into the output directory when
they are run. They are generated on demand and are not kept in the repository,
so the numbers can never fall behind the code:

| File | What it is for |
|---|---|
| `quality_summary.csv` | the headline table: mean before, mean after and mean change per metric, with the direction of improvement |
| `quality_per_image.csv` | every image's before, after and change, so the summary can be checked and the failures found |
| `quality_ranking.csv` | images ordered by measured quality, with the group and the measure used |

Every column is a no-reference measure of the image itself. Nothing is scored
against a reference image, because none exists.

## Evaluation method

There is no clean reference image for a live-scan capture, so the system does
not compute PSNR, SSIM, MSE, or any score against a ground-truth mask or ridge
map. Quality is judged by four published no-reference measures, each computed
over the segmented foreground only, on the same image before and after
enhancement:

1. **Orientation Certainty Level** - from the eigenvalues of the block
   gradient covariance matrix, `OCL = 1 - lambda_min / lambda_max`
   (Lim, Jiang & Yau 2002).
2. **Orientation coherence** -
   `sqrt((Gxx-Gyy)^2 + 4 Gxy^2) / (Gxx+Gyy)` (Bazen & Gerez 2002).
3. **Gabor-response quality** - the standard deviation of the responses of a
   Gabor bank across orientations, per block (Shen, Kot & Koo 2001).
4. **Valid ridge area** - the share of foreground blocks whose Gabor response
   spread clears a threshold calibrated on captured FVC2004 DB1 images.

Two optional external measures run only if the NIST tools are installed, and
are skipped with a message otherwise: **NFIQ 2.0** (ISO/IEC 29794-4) and the
**MINDTCT** minutiae count from NBIS. Neither is a dependency.

The ridge-validation overlay is also a no-reference check: it compares the
enhanced ridges against the ridges visible in the capture itself, so it needs
no reference image.

## Quality grouping

FVC publishes no difficulty labels and none are invented. `run.py rank` orders
images by a **measured** score - NFIQ 2.0 where available, otherwise the
orientation coherence of the capture over its segmented foreground - and cuts
them into three equal groups named "lower / middle / upper third". The measure
used is stated in the output and written into the CSV, so the groups can never
be mistaken for labels supplied with the dataset.

## Scope

The FVC set-B databases are the freely distributed subsets: ten subjects, eight
impressions each, 80 images per database. FVC2004 DB1 set B is the primary
database used here.

| Database | Size | Sensor | Resolution |
|---|---|---|---|
| DB1_B | 640 x 480 | optical | 500 dpi |
| DB2_B | 328 x 364 | optical | 500 dpi |
| DB3_B | 300 x 480 | thermal sweeping | 512 dpi |
| DB4_B | 288 x 384 | synthetic (SFinGe) | 500 dpi |

DB4 is synthetically generated rather than captured; the system flags it as
such so a result quoted from it is not mistaken for a sensor measurement. All
four load and process; pass `--database` to choose.

No noise is added anywhere. The images are used exactly as distributed.

## Limitations

- Part of the faint periphery of a print is cut from the mask, where ridge
  evidence fades. Enlarging the mask was tested and admitted more background
  than it recovered print, so the conservative setting was kept.
- The enhanced ridges are slightly thicker than the captured ones, which is
  inherent to Gabor reconstruction at a fixed envelope width.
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
    python run.py evaluate --root <FVC> --database DB1_B  quality before/after
    python run.py rank --root <FVC> --database DB1_B      rank by measured quality
    python run.py figures  --root <FVC> --database DB1_B  regenerate the figures
    python run.py calibrate --root <FVC>                  region-mask feature spread
    python run.py flowchart                              regenerate the flowchart

`python -m fes` is equivalent to `python run.py`.

The databases are not included in this repository. `<FVC>` is either one
database folder (`DB1_B`) or a parent holding several (`FVC2004`). Set-B images
are distributed by the FVC organisers.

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
