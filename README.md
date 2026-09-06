# Fingerprint Enhancement System (Mode B)

An end-to-end system that restores ridge clarity in degraded fingerprint
images, built on the orientation-field and ridge-frequency Gabor method of
Hong, Wan and Jain (1998). Four member-owned modules are integrated into one
working application with a desktop interface, batch processing, PDF reporting
and a measured no-reference quality evaluation.

The system is evaluated on **all four databases of FVC2004 set B**, which cover
an optical sensor, a second optical sensor at a different size, a thermal
sweeping sensor and a synthetic generator. The loader reads any database in
the FVC layout; the per-database capture resolutions it knows are FVC2004's.
These are real live-scan captures, so no image has a clean counterpart and
**no full-reference metric is used anywhere**: PSNR, SSIM and MSE are not
applicable and are not implemented. Quality is measured with no-reference
metrics computed on each image before and after enhancement.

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

Measured over all 320 images of FVC2004 set B, 80 per database
(`python run.py evaluate --root <FVC2004> --database DB1_B`). Every value is a
no-reference measure computed on the same image before and after enhancement.
Higher is better throughout. "Improved" is the share of the 80 images on which
that measure rose.

| Database | Orientation certainty | Coherence | Gabor response | Valid ridge area (%) |
|---|---|---|---|---|
| **DB1_B** optical | 0.804 → 0.954 (100%) | 0.695 → 0.919 (100%) | 412.4 → 609.5 (100%) | 72.3 → 87.1 (98%) |
| **DB2_B** optical | 0.746 → 0.944 (100%) | 0.624 → 0.900 (100%) | 148.7 → 433.8 (100%) | 14.7 → 78.7 (100%) |
| **DB3_B** thermal | 0.798 → 0.956 (100%) | 0.694 → 0.914 (99%) | 557.7 → 553.2 (36%) | 72.2 → 72.1 (55%) |
| **DB4_B** synthetic | 0.749 → 0.953 (100%) | 0.630 → 0.904 (100%) | 234.4 → 597.1 (100%) | 39.1 → 88.3 (100%) |

The absolute levels sit slightly below an earlier version of this table because
the boundary growth was raised from 4 to 8. That admits more of the faint print
periphery, and every measure is computed over the whole detected print, so a
larger and harder measurement window lowers the score before and after alike.
The alternative would have been to keep flattering numbers by measuring less of
the print, which is the failure mode these measures exist to prevent.

The two orientation measures improve on every image of every database, and
they are the ones to weigh most heavily: they share no machinery with the
Gabor filtering that produces the output, so they are not partly
self-confirming.

**DB3 is reported as measured, not as hoped.** On the thermal sweeping sensor
the two Gabor-based measures do not improve across the database: the Gabor
response falls slightly and rises on only 36% of images, and valid ridge area
is flat. Its orientation certainty and coherence still improve on all 80 and
79 of 80 respectively. A candidate explanation, stated as a hypothesis and not
a finding, is that thermal sweep reconstruction produces directional
streaking, and a measure that rewards one strong orientation and weak others
cannot tell a streak from a ridge, so removing sweep artefacts is recorded as
a loss. This is discussed in section 4.2.2 of the report chapters.

Four defects and settings were corrected after this anomaly was first
reported, and DB3 had the most to gain from every one of them, so they were an
obvious alternative explanation for it. None of them is the explanation: the
anomaly is unchanged across all of them, moving 39%, 41%, 36% on the Gabor
response as the segmentation was fixed, the padding excluded, the holes closed
and the mask grown. The streaking hypothesis therefore still stands, and it
still stands only as a hypothesis.

None of these measures requires a reference: each is a property of the image
itself.

These four are published measures with citations, listed under Evaluation
method below. Each is computed over the whole detected print, so an area the
system leaves blank stays inside the measurement window and drags the score
down. They cannot be satisfied by processing less of the image, which is why
they are quoted first.

The **ridge support** percentage reported by the validation overlay is a
separate check defined for this project, not a standard index: it asks whether
the ridges drawn were present in the capture, which no measure computed on the
output alone can answer. It is never quoted on its own, because it only
examines the pixels the system chose to draw, so discarding a difficult region
raises it. It is always reported beside **ridge coverage**, the share of the
ridge visible in the capture that the output reproduces, which is what detects
that. Over all 320 images the correlation between filtering less of the print
and scoring higher on support is +0.38: the 36 images that filter under 70% of
their visible ridge average 91.7% support, while the 134 that filter over 85%
average 95.4%.

The report chapters in `fes/docs` analyse twelve selected images in detail,
chosen by a stated rule rather than by appearance; the table above is the
whole-database run of the tool.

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
   spread clears a fixed threshold of 250, the 25th percentile of the spread
   over 2,967 foreground blocks of twelve captured FVC2004 DB1 set B images.
   It is absolute rather than per-image so the before and after figures stay
   comparable.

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
impressions each, 80 images per database. All four FVC2004 set-B databases are
used, and results are reported per database rather than pooled, because the
four sensors behave differently.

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

- **The system does not detect the whole print on every capture, and this is
  the largest limitation.** Ridge is lost in two places: some never enters the
  segmented print, and some enters it but is classified unrecoverable.
  Measured over all 320 images, the share of the visible ridge that is
  detected, retained and filtered averages 92.9% on DB1, 81.3% on DB2, 77.0%
  on DB3 and 80.1% on DB4; the worst single image retains 53.3%, 36 images
  fall under 70%, and 186 of the 320 fall below 85%. Growing the mask further
  recovers more of it but admits the faint periphery with it, so the boundary
  growth is set at the point where that exchange turns bad rather than at the
  point that maximises coverage. Raising it in the interface is the adjustment
  that recovers the most on a capture whose edges matter.
- This limitation is invisible to ridge support and visible in ridge coverage
  and in the quality measures, which is the reason those are reported the way
  they are above. Raising the unrecoverable threshold from 2.5 to 8.0 discards
  19.4% of the print, raises support from 94.9% to 96.2%, and lowers ridge
  coverage from 65.0% to 53.2% and orientation certainty from 0.963 to 0.931.
  At 15.0 it discards 57.1% and coverage falls to 28.3%, while support rises
  again to 97.7%. Support quoted alone would call that the best setting of the
  six, which is exactly why it is never quoted alone.
- The enhanced ridges are slightly thicker than the captured ones, which is
  inherent to Gabor reconstruction at a fixed envelope width.
- Areas where the ridge signal has been destroyed are classified
  unrecoverable and left blank rather than filled in. This is deliberate:
  there is no evidence there to restore, and inventing ridges would be worse
  than declaring the gap. Only contiguous areas of at least eight blocks are
  blanked; a scar, a crease or a small damaged patch is carried through by the
  interpolated orientation and frequency instead of being punched out. The
  threshold was two blocks, which was too small to mean anything: it left
  small islands blanked inside print that was otherwise filtered right up to
  their edges, which is not a defensible position to take. Either the evidence
  in a region is too poor to filter, in which case the whole region goes, or
  it is not, in which case a patch inside it should not be punched out.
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
  500 dpi, interpolation kernel 7 x 7 with variance 9, low-pass 7 x 7, and
  rejection below 40 per cent recoverable.
- Deviation from the paper, stated explicitly: the Gabor space constants are
  dx = dy = 3.0 with wg = 15, where the paper uses 4.0 with 11. A tuning study
  over nineteen fully specified settings on twelve captures spanning the four
  sensors preferred an envelope of 3.0 on twelve of the twelve images and a
  kernel of 15 on eleven of them: a narrower envelope inside a wider window
  follows the ridge where it curves while still covering a full period. Both
  remain adjustable in the interface.
- Deviation from the paper, stated explicitly: section 2.6 classifies blocks
  with a one-nearest-neighbour rule over six prototypes clustered from 2,000
  hand-labelled patterns. No hand-labelled set exists here, so per-feature
  boundaries were calibrated instead against 10,970 in-print blocks taken from
  40 captured FVC2004 DB1 set B images, each boundary sitting at the tenth
  percentile of that distribution (`python run.py calibrate`). The
  unrecoverable threshold is the one exception: it is not DB1's own
  percentile, because the x-signature amplitude scales with sensor contrast
  and DB1's value rejected far too much on the weaker sensors. It is fixed at
  2.5, the value at which no database loses an appreciable share of its
  visible ridge.
- No third-party fingerprint library is used. The system is built on OpenCV,
  NumPy, SciPy, scikit-image, Pillow, matplotlib and pandas only; every stage
  of the method is implemented in this codebase.
- No deep learning is used. The problem here is noise degradation, which the
  classical method addresses directly, and no domain-matched training data is
  available for this dataset.
- AI assistance was used during development and is disclosed in accordance
  with the assignment's AI usage policy.
