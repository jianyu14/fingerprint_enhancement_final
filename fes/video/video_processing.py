# Extra effort: Video Processing - real-time per-frame fingerprint enhancement.
"""Ingest a video stream and run the enhancement pipeline on each frame.

Each frame is treated as a fingerprint input and passed through the full
M1->M4 pipeline; the annotated frame shows the enhanced result. A demo video
can be assembled from a folder of fingerprint images so the requirement is
demonstrable without native fingerprint video.
"""
import glob, os
from dataclasses import dataclass
from typing import Optional, Callable
import cv2, numpy as np

from config import DEFAULT_CONFIG
from common.calibration import calibrate

from pipeline import pipeline


@dataclass
class FrameResult:
    index: int
    annotated: np.ndarray


def process_frame(frame, cfg=DEFAULT_CONFIG):
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    img = calibrate(grey, cfg.calibration)["image"]
    res = pipeline.run(img, cfg)
    enh = cv2.cvtColor(res["enhanced"], cv2.COLOR_GRAY2BGR)
    both = np.hstack([cv2.cvtColor(cv2.resize(img, enh.shape[1::-1]),
                                   cv2.COLOR_GRAY2BGR), enh])
    cv2.putText(both, "input | enhanced", (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return FrameResult(0, both)


def process_stream(source, out_path=None, show=False,
                   max_frames=None, cfg=DEFAULT_CONFIG, on_frame=None):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video source: {source}")
    writer = None; n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = process_frame(frame, cfg); res.index = n
            if out_path is not None:
                if writer is None:
                    h, w = res.annotated.shape[:2]
                    writer = cv2.VideoWriter(out_path,
                                             cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 10.0,
                                             (w, h))
                writer.write(res.annotated)
            if show:
                cv2.imshow("Fingerprint video", res.annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if on_frame:
                on_frame(res)
            n += 1
            if max_frames is not None and n >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return {"frames": n, "output": out_path}


def build_demo_video(image_glob, out_path, fps=5, size=(300, 400), limit=40):
    paths = sorted(glob.glob(image_glob))[:limit]
    if not paths:
        raise ValueError(f"No images matched: {image_glob}")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        writer.write(cv2.cvtColor(cv2.resize(im, size), cv2.COLOR_GRAY2BGR))
    writer.release()
    return out_path
