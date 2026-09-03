# The single entry point for the whole system.
"""One command connects every part of the system.

    python run.py                       open the application (default)
    python run.py enhance   ...         enhance an image or a folder
    python run.py evaluate  ...         no-reference quality, before and after
    python run.py rank      ...         rank images by measured quality
    python run.py figures   ...         regenerate the result figures
    python run.py calibrate ...         report the region-mask feature spread
    python run.py flowchart ...         regenerate the methodology flowchart

Running with no arguments opens the desktop application, which is what most
use of the system looks like; the subcommands exist so that the batch work and
the experiments are reachable from the same place rather than from a scatter
of separate scripts.
"""

import argparse
import os
import sys

DATASET_HINT = ("an FVC folder: either one database (DB1_B) or a parent "
                "holding several (FVC2004)")


def _open_application(_args):
    """Launch the desktop application."""
    from .ui.desktop import main as desktop_main
    desktop_main()


def _enhance(args):
    """Enhance one image or a whole folder, writing the results out."""
    import cv2
    from .config import DEFAULT_CONFIG
    from .pipeline import run_file, validation_overlay
    from .reporting import report
    from .shared import dataset

    if not args.image and not args.folder:
        raise SystemExit("enhance: provide --image or --folder")

    os.makedirs(args.out, exist_ok=True)
    paths = [args.image] if args.image else dataset.collect(args.folder)
    if not paths:
        raise SystemExit(f"No images found under {args.folder}")

    entries = []
    for path in paths:
        result = run_file(path, DEFAULT_CONFIG, want_stages=args.pdf)
        name = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(args.out, name + "_enhanced.png"),
                    result["enhanced"])
        cv2.imwrite(os.path.join(args.out, name + "_binary.png"),
                    result["binary"])
        stats = result["region_stats"]
        print(f"{name}: ridge spacing {result['wavelength']:.1f} px, "
              f"print {stats['print_coverage_pct']:.0f}%, "
              f"well-defined {stats['well_defined_pct']:.0f}%, "
              f"{'accepted' if stats['accepted'] else 'REJECTED'}")
        entries.append((name, result))

    print(f"\nProcessed {len(entries)} image(s) into {args.out}")
    if args.pdf and entries:
        if len(entries) == 1:
            name, result = entries[0]
            overlay, agreement = validation_overlay(result)
            path = report.export_single(
                result, name, os.path.join(args.out, name + "_report.pdf"),
                overlay, agreement)
        else:
            path = report.export_contact_sheet(
                entries, os.path.join(args.out, "batch_report.pdf"))
        print(f"Report written: {path}")


def _evaluate(args):
    from .evaluation import experiments
    experiments.evaluate(args.root, args.database, args.limit, args.out,
                         with_external=not args.no_external)


def _rank(args):
    from .evaluation import experiments
    experiments.rank_by_quality(args.root, args.database, args.limit, args.out)


def _figures(args):
    from .evaluation import experiments
    experiments.figures(args.root, args.database, args.out, args.count)


def _calibrate(args):
    from .evaluation import experiments
    experiments.calibrate_regions(args.root, args.database, args.images)


def _flowchart(args):
    from .reporting import flowchart
    flowchart.write(args.out)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Fingerprint Enhancement System (Mode B). "
                    "Run with no arguments to open the application.")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("gui", help="open the desktop application")

    enhance = subparsers.add_parser(
        "enhance", help="enhance an image or a folder of images")
    enhance.add_argument("--image", help="a single image to enhance")
    enhance.add_argument("--folder", help="a folder of images to enhance")
    enhance.add_argument("--out", default="outputs", help="output directory")
    enhance.add_argument("--pdf", action="store_true",
                         help="also export a PDF report")

    evaluate = subparsers.add_parser(
        "evaluate",
        help="measure no-reference quality before and after enhancement")
    evaluate.add_argument("--root", required=True, help=DATASET_HINT)
    evaluate.add_argument("--database", nargs="*", default=None,
                          help="database folders to use, e.g. DB1_B DB2_B; "
                               "all of them if omitted")
    evaluate.add_argument("--limit", type=int, default=None,
                          help="stop after this many images")
    evaluate.add_argument("--out", default="outputs")
    evaluate.add_argument("--no-external", action="store_true",
                          help="skip NFIQ 2.0 and MINDTCT even if installed")

    rank = subparsers.add_parser(
        "rank", help="rank and group images by a measured quality score")
    rank.add_argument("--root", required=True, help=DATASET_HINT)
    rank.add_argument("--database", nargs="*", default=None)
    rank.add_argument("--limit", type=int, default=None)
    rank.add_argument("--out", default="outputs")

    figures = subparsers.add_parser(
        "figures", help="regenerate the result figures")
    figures.add_argument("--root", required=True, help=DATASET_HINT)
    figures.add_argument("--database", nargs="*", default=None)
    figures.add_argument("--out", default="outputs")
    figures.add_argument("--count", type=int, default=8)

    calibrate = subparsers.add_parser(
        "calibrate", help="report the region-mask feature distribution")
    calibrate.add_argument("--root", required=True, help=DATASET_HINT)
    calibrate.add_argument("--database", nargs="*", default=None)
    calibrate.add_argument("--images", type=int, default=40)

    flowchart = subparsers.add_parser(
        "flowchart", help="regenerate the methodology flowchart")
    flowchart.add_argument("--out", default="docs")

    return parser


_COMMANDS = {
    None: _open_application, "gui": _open_application,
    "enhance": _enhance, "evaluate": _evaluate, "rank": _rank,
    "figures": _figures, "calibrate": _calibrate, "flowchart": _flowchart,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        _COMMANDS[args.command](args)
    except KeyboardInterrupt:
        sys.exit(130)
    except FileNotFoundError as error:
        raise SystemExit(f"File not found: {error}")


if __name__ == "__main__":
    main()
