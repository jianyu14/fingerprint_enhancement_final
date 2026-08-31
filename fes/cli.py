# The single entry point for the whole system.
"""One command connects every part of the system.

    python run.py                       open the application (default)
    python run.py enhance   ...         enhance an image or a folder
    python run.py evaluate  ...         score the system against ground truth
    python run.py figures   ...         regenerate the result figures
    python run.py calibrate ...         re-derive the region-mask boundaries
    python run.py flowchart ...         regenerate the methodology flowchart

Running with no arguments opens the desktop application, which is what most
use of the system looks like; the subcommands exist so that the batch work and
the experiments are reachable from the same place rather than from a scatter
of separate scripts.
"""

import argparse
import os
import sys

DEFAULT_DATASET_HINT = ("the dataset folder containing Real/ and "
                        "Altered/Simple, Altered/Medium, Altered/Hard")


def _open_application(_args):
    """Launch the desktop application."""
    from .ui.desktop import main as desktop_main
    desktop_main()


def _ground_truth_for(path):
    """(scores, reference) for one image, or (None, None) with no clean twin.

    The exported report shows and quotes the same ground-truth comparison the
    application does, so a report produced from the command line is not
    quietly thinner than one produced from the interface.
    """
    import cv2
    from .config import DEFAULT_CONFIG
    from .evaluation import groundtruth, metrics
    from .pipeline import run_file
    from .shared import dataset
    from .shared.calibration import calibrate

    reference_path = dataset.find_reference_for(path)
    if reference_path is None:
        return None, None
    info = dataset.parse_image_name(path)
    clean = calibrate(dataset.read_raw(reference_path),
                      DEFAULT_CONFIG.calibration)["image"]
    result = run_file(path, DEFAULT_CONFIG)
    if clean.shape != result["input"].shape:
        clean = cv2.resize(clean, (result["input"].shape[1],
                                   result["input"].shape[0]))
    level = info.get("level", "Simple")
    mask, ridges = groundtruth.for_level(clean, level)
    rotated = groundtruth.rotate(
        clean, groundtruth.LEVEL_ROTATION.get(level, 0.0), border_value=255)
    return metrics.evaluate(result, mask, ridges, rotated), rotated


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
    paths = []
    if args.image:
        paths = [args.image]
    else:
        extensions = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")
        for directory, _, files in os.walk(args.folder):
            for name in sorted(files):
                if not name.lower().endswith(extensions):
                    continue
                path = os.path.join(directory, name)
                if args.all or dataset.is_in_scope(path):
                    paths.append(path)

    entries = []
    for path in paths:
        result = run_file(path, DEFAULT_CONFIG, want_stages=args.pdf)
        name = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(args.out, name + "_enhanced.png"),
                    result["enhanced"])
        cv2.imwrite(os.path.join(args.out, name + "_binary.png"),
                    result["binary"])
        stats = result["region_stats"]
        print(f"{name}: wavelength {result['wavelength']:.1f} px, "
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
                overlay, agreement, *_ground_truth_for(paths[0]))
        else:
            path = report.export_contact_sheet(
                entries, os.path.join(args.out, "batch_report.pdf"))
        print(f"Report written: {path}")


def _evaluate(args):
    from .evaluation import experiments
    experiments.evaluate(args.root, args.per_level, args.seed, args.out)


def _figures(args):
    from .evaluation import experiments
    experiments.figures(args.root, args.out, args.per_level, args.seed)


def _calibrate(args):
    from .evaluation import experiments
    experiments.calibrate_regions(args.root, args.images, args.seed)


def _flowchart(args):
    from .reporting import flowchart
    flowchart.write(args.out)


def _video(args):
    from .ui import video
    os.makedirs(args.out, exist_ok=True)
    source = args.source
    if os.path.isdir(source):
        source = video.build_demo_video(
            os.path.join(source, "*.*"),
            os.path.join(args.out, "video_in.mp4"))
        print(f"Fallback clip assembled from stills: {source}")
    summary = video.process_stream(
        source, out_path=os.path.join(args.out, "video_annotated.mp4"),
        max_frames=args.max_frames, fast=args.fast)
    print(f"Processed {summary['frames']} frames from {summary['source']} "
          f"at {summary['mean_fps']:.1f} fps ({summary['mode']} mode)")
    print(f"Written: {summary['output']}")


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
    enhance.add_argument("--all", action="store_true",
                         help="include the structurally damaged images "
                              "(person15 onward), which are outside scope")

    evaluate = subparsers.add_parser(
        "evaluate", help="score the system against the clean reference twins")
    evaluate.add_argument("--root", required=True, help=DEFAULT_DATASET_HINT)
    evaluate.add_argument("--per-level", type=int, default=40,
                          help="images sampled from each noise level")
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--out", default="outputs")

    figures = subparsers.add_parser(
        "figures", help="regenerate the result figures")
    figures.add_argument("--root", required=True, help=DEFAULT_DATASET_HINT)
    figures.add_argument("--out", default="outputs")
    figures.add_argument("--per-level", type=int, default=8)
    figures.add_argument("--seed", type=int, default=7)

    calibrate = subparsers.add_parser(
        "calibrate", help="re-derive the region-mask decision boundaries")
    calibrate.add_argument("--root", required=True, help=DEFAULT_DATASET_HINT)
    calibrate.add_argument("--images", type=int, default=60)
    calibrate.add_argument("--seed", type=int, default=0)

    flowchart = subparsers.add_parser(
        "flowchart", help="regenerate the methodology flowchart")
    flowchart.add_argument("--out", default="docs")

    video = subparsers.add_parser(
        "video", help="run the pipeline over a video, frame by frame")
    video.add_argument("--source", required=True,
                       help="a camera index (0), a video file, or a folder "
                            "of images to assemble into a fallback clip")
    video.add_argument("--fast", action="store_true",
                       help="process at reduced resolution for a higher "
                            "frame rate")
    video.add_argument("--out", default="outputs")
    video.add_argument("--max-frames", type=int, default=60)

    return parser


_COMMANDS = {
    None: _open_application, "gui": _open_application,
    "enhance": _enhance, "evaluate": _evaluate, "figures": _figures,
    "calibrate": _calibrate, "flowchart": _flowchart, "video": _video,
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
