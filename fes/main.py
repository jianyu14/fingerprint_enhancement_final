# Mode B - command-line entry point for the fingerprint enhancement system.
"""Run the pipeline on one image or a folder, saving the enhanced outputs.

    python main.py --image fingerprint.bmp --out outputs
    python main.py --folder images/ --out outputs --pdf
    python gui.py                                   # interactive interface

By default a folder run processes only the noise-degraded prints the system
targets (person01 to person14). Pass --all to include the structurally
damaged images as well; the enhancement will run, but the scope note in the
README explains why the result is not meaningful for those.
"""

import argparse
import os

import cv2

from common import dataset
from common.calibration import calibrate
from config import DEFAULT_CONFIG
from pipeline import pipeline
from reporting import pdf_report

_IMAGE_EXTENSIONS = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")


def process(path, out_dir, want_stages=False):
    """Enhance one image, write its outputs, and return (name, result)."""
    raw = dataset.read_raw(path)
    calibration = calibrate(raw, DEFAULT_CONFIG.calibration)
    result = pipeline.run(calibration["image"], DEFAULT_CONFIG,
                          want_stages=want_stages)
    result["calibration"] = calibration

    name = os.path.splitext(os.path.basename(path))[0]
    cv2.imwrite(os.path.join(out_dir, name + "_enhanced.png"),
                result["enhanced"])
    cv2.imwrite(os.path.join(out_dir, name + "_binary.png"), result["binary"])

    stats = result["region_stats"]
    print(f"{name}: wavelength {result['wavelength']:.1f} px, "
          f"print {stats['print_coverage_pct']:.0f}%, "
          f"well-defined {stats['well_defined_pct']:.0f}%, "
          f"{'accepted' if stats['accepted'] else 'REJECTED (too corrupted)'}")
    return name, result


def _folder_images(folder, include_all):
    for directory, _, files in os.walk(folder):
        for name in sorted(files):
            if not name.lower().endswith(_IMAGE_EXTENSIONS):
                continue
            path = os.path.join(directory, name)
            if include_all or dataset.is_in_scope(path):
                yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="a single image to enhance")
    parser.add_argument("--folder", help="a folder of images to enhance")
    parser.add_argument("--out", default="outputs", help="output directory")
    parser.add_argument("--all", action="store_true",
                        help="include the structurally damaged images "
                             "(person15 onward), which are outside scope")
    parser.add_argument("--pdf", action="store_true",
                        help="also export a PDF report of the run")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.image:
        name, result = process(args.image, args.out, want_stages=args.pdf)
        if args.pdf:
            overlay, agreement = pipeline.validation_overlay(result)
            path = pdf_report.export_single(
                result, name, os.path.join(args.out, name + "_report.pdf"),
                overlay, agreement)
            print(f"Report written: {path}")
        return

    if args.folder:
        entries = []
        for path in _folder_images(args.folder, args.all):
            entries.append(process(path, args.out))
        print(f"\nProcessed {len(entries)} images into {args.out}")
        if args.pdf and entries:
            path = pdf_report.export_contact_sheet(
                entries, os.path.join(args.out, "batch_report.pdf"))
            print(f"Report written: {path}")
        return

    parser.error("provide --image or --folder (or run gui.py)")


if __name__ == "__main__":
    main()
