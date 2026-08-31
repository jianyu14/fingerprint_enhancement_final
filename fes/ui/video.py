# Extra effort: Video Processing - per-frame enhancement of a video stream.
"""Ingests a video stream and runs the enhancement pipeline on each frame.

Sources
-------
Three kinds of source are accepted, and the first two are genuine streams:

    a camera index (0, 1, ...)   live capture from an attached camera
    a path to a video file       an existing recording
    a folder of images           assembled into a clip first, as a fallback
                                 for demonstrating the feature where no
                                 camera or recording is available

The folder case is explicitly a fallback. It is a convenience for showing the
per-frame processing when no camera is present, not evidence that the system
ingests video, and it is labelled as such wherever it is offered.

Throughput
----------
The full pipeline costs about 530 ms per 300 x 400 frame on a typical laptop,
which is roughly 2 frames per second - useful, but not real time. A fast mode
processes a reduced-resolution copy of each frame, which brings it to roughly
8 frames per second at some cost in fine ridge detail.

The measured rate is reported by ``process_stream`` and drawn on each frame,
so the throughput can be read off the output rather than taken on trust. No
claim of real-time performance is made.
"""

import glob
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from .. import pipeline
from ..config import DEFAULT_CONFIG
from ..shared.calibration import calibrate

# Longest edge a frame is reduced to in fast mode, in pixels.
FAST_MODE_HEIGHT = 200


@dataclass
class FrameResult:
    """One processed frame and the numbers that came with it."""

    index: int
    annotated: np.ndarray
    fps: float
    wavelength: float
    print_coverage: float


def open_source(source):
    """Open a camera index, a video file, or raise a clear error.

    A bare number, as an integer or a string of digits, is treated as a camera
    index; anything else is treated as a path.
    """
    if isinstance(source, int) or (isinstance(source, str)
                                   and source.strip().isdigit()):
        index = int(source)
        capture = cv2.VideoCapture(index)
        label = f"camera {index}"
    else:
        capture = cv2.VideoCapture(str(source))
        label = os.path.basename(str(source))
    if not capture.isOpened():
        raise ValueError(
            f"Cannot open video source: {source}. For a camera, check that "
            "one is attached and not in use by another application.")
    return capture, label


def process_frame(frame, cfg=DEFAULT_CONFIG, fast=False):
    """Enhance a single frame and return the input beside the result."""
    grey = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3 else frame)
    if fast and grey.shape[0] > FAST_MODE_HEIGHT:
        scale = FAST_MODE_HEIGHT / float(grey.shape[0])
        grey = cv2.resize(grey, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)

    calibrated = calibrate(grey, cfg.calibration)["image"] if not fast else grey
    result = pipeline.run(calibrated, cfg)

    left = cv2.cvtColor(calibrated, cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(result["enhanced"], cv2.COLOR_GRAY2BGR)
    return np.hstack([left, right]), result


def _annotate(canvas, index, fps, result, fast):
    """Draw the frame number, the measured rate and the key readings."""
    height = canvas.shape[0]
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(canvas, "input  |  enhanced", (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    mode = "fast" if fast else "full"
    cv2.rectangle(canvas, (0, height - 22), (canvas.shape[1], height),
                  (0, 0, 0), -1)
    cv2.putText(canvas,
                f"frame {index}   {fps:.1f} fps ({mode})   "
                f"ridge {result['wavelength']:.1f} px   "
                f"print {result['region_stats']['print_coverage_pct']:.0f}%",
                (6, height - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def process_stream(source, out_path=None, show=False, max_frames=None,
                   cfg=DEFAULT_CONFIG, on_frame: Optional[Callable] = None,
                   fast=False, stop=None):
    """Run the pipeline over every frame of a stream.

    ``stop`` is an optional callable checked between frames, so an interface
    can end a live capture without waiting for the frame limit.

    Returns a summary including the measured frame rate, which is what the
    throughput claim in the report should be based on.
    """
    capture, label = open_source(source)
    writer = None
    count = 0
    started = time.perf_counter()
    fps = 0.0
    try:
        while True:
            if stop is not None and stop():
                break
            ok, frame = capture.read()
            if not ok:
                break

            frame_started = time.perf_counter()
            canvas, result = process_frame(frame, cfg, fast)
            elapsed = time.perf_counter() - frame_started
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            canvas = _annotate(canvas, count, fps, result, fast)

            if out_path is not None:
                if writer is None:
                    height, width = canvas.shape[:2]
                    writer = cv2.VideoWriter(
                        out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                        max(min(fps, 30.0), 1.0), (width, height))
                writer.write(canvas)
            if show:
                cv2.imshow("Fingerprint video", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if on_frame:
                on_frame(FrameResult(
                    count, canvas, fps, result["wavelength"],
                    result["region_stats"]["print_coverage_pct"]))
            count += 1
            if max_frames is not None and count >= max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    total = time.perf_counter() - started
    return {"frames": count, "output": out_path, "source": label,
            "seconds": total,
            "mean_fps": (count / total) if total > 0 else 0.0,
            "mode": "fast" if fast else "full"}


def build_demo_video(image_glob, out_path, fps=5, size=(300, 400), limit=40):
    """Assemble a clip from a folder of stills.

    This is the fallback source described at the top of the module: it makes
    the per-frame processing demonstrable without a camera. It is not itself a
    demonstration of stream ingestion.
    """
    paths = sorted(glob.glob(image_glob))[:limit]
    if not paths:
        raise ValueError(f"No images matched: {image_glob}")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, size)
    try:
        for path in paths:
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            writer.write(cv2.cvtColor(cv2.resize(image, size),
                                      cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    return out_path
