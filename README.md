# Fingerprint Enhancement System — Mode B

Classical fingerprint enhancement adapted from Hong, Wan and Jain (1998), for BMDS2133 Image Processing, TAR UMT.

## Run

Install dependencies once with `python -m pip install -r requirements.txt`. Start the application with `python run.py`. Select an image, wait for the result, inspect the stages and readings, and export the current result as a PDF. No other command is required for normal use or the demo.

## Pipeline

1. Resize uniformly to a 640 × 480 canvas and pad with white. Smaller images can be enlarged; aspect ratio is preserved.
2. M1: selective switching median, Immerkær noise estimation, Non-Local Means, percentile contrast stretching and mean–variance normalisation.
3. M2: Sobel gradients, block gradient structure tensor and doubled-angle orientation smoothing.
4. M3: oriented x-signature, peak spacing, interpolation and smoothing of wavelength estimates.
5. M4: amplitude/darkness foreground segmentation using Otsu, mask cleanup, project-specific region classification and orientation/frequency-tuned Gabor convolution.
6. Generate greyscale and binary outputs from the same Gabor response; calculate quality and approximate evidence overlap.

The main foreground segmentation runs after the orientation and frequency estimates. The region classifier adapts the reference method rather than reproducing it exactly. Gabor kernels are implemented in this project with NumPy and OpenCV. The active pipeline does not use CLAHE, DWT, FFT, deep learning or an external fingerprint-enhancement package.

## Defaults

Kernel 15; envelope 3.0; block 16; denoise Auto; boundary growth 8; unrecoverable threshold 2.5. Auto estimates NLM strength and clips it to 3–12. Manual zero skips NLM only; switching median still runs. The offered ranges are project choices, not universal optimal limits.

## Readings and limits

OCL and coherence measure related directional properties. Gabor-response quality and valid ridge area use an evaluation Gabor bank. These compare calibrated input with enhanced greyscale within the detected foreground.

Ridge support and coverage compare the binary output with approximate dark-region evidence from the preprocessed input. Read them together. Excluding difficult areas can increase support while reducing coverage. These checks depend on the foreground mask and do not establish completeness outside it. Green does not prove correct ridges; red does not prove false ridges.

Retention PASS/FAIL is an area rule, not an accuracy certificate. It does not stop filtering. No metric certifies perfect reconstruction or improved recognition. Comparing PSNR/SSIM/MSE with the degraded capture would not establish successful restoration.

Object detection is not used in the current demonstration or single-image PDF. Unused helpers do not establish compliance with an active bounding-box/contour requirement.

FVC2004 DB1 and DB2 are optical, DB3 is thermal sweeping and DB4 is synthetic. No clean pairs, official difficulty labels or added noise are assumed. Recognised FVC2004 paths use their documented DPI, including 512 dpi for DB3; other paths use the configured fallback.

The GUI displays the current image's values. CSVs preserve named-image results and settings. An explicitly labelled twelve-image mean is a separate aggregate. CSVs are supporting records, not something that must be presented.

## Presentation and report materials

- [Two-person script, slide plan, settings and Q&A](outputs/report_review/PRESENTATION_SCRIPT.md)
- [Section-by-section corrections to apply manually](outputs/report_review/REPORT_CORRECTIONS.md)
- [Citation audit and unresolved attributions](outputs/report_review/CITATION_AUDIT.md)
- [Checked PDF example](outputs/report_review/example_export.pdf)
- [Current flowchart](outputs/report_review/flowchart.png)
- [Verified demo readings](outputs/report_review/demo_readings_verified.csv)
- [Twelve default cases](outputs/report_review/twelve_default_verified.csv)
- [Rechecked selected settings](outputs/report_review/table_4_10_rechecked.csv)

Review outputs may be excluded from version control. This review reran twelve defaults, twelve previously selected configurations and four demo states. It did not rerun every historical sweep or conduct a new global best-settings search. Some borrowed illustration attributions remain unresolved; see the audit.

`fes/pipeline.py` connects M1–M4; `fes/config.py` holds defaults; `fes/evaluation/quality.py` defines quality readings; `fes/ui/desktop.py` builds the GUI; `fes/reporting/report.py` exports PDFs. Development scripts in `tools/` are not an alternative user interface.

Optional NFIQ2/NBIS hooks do not mean the tools were installed or run. A minutiae count cannot establish genuine versus spurious minutiae without additional evidence.

## References

- Hong, Wan and Jain (1998): https://doi.org/10.1109/34.709565
- Buades, Coll and Morel (2005): https://doi.org/10.1109/CVPR.2005.38
- Immerkær (1996): https://doi.org/10.1006/cviu.1996.0060
- Lim, Jiang and Yau (2002): https://doi.org/10.1109/ICIP.2002.1038062
- Bazen and Gerez (2002): https://doi.org/10.1109/TPAMI.2002.1017618
- Shen, Kot and Koo (2001): https://doi.org/10.1007/3-540-45344-X_39

Disclose library and AI assistance truthfully in the assignment disclosure. This does not require adding AI authorship to commits.
