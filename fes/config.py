"""Central configuration for the fingerprint enhancement system (Mode B).

Tunable parameters that belong to the shared core requirements are gathered
here so that runs are reproducible and no module relies on a hidden literal.

Parameters that belong to one enhancement stage live with that stage instead,
next to the reasoning and the measurements that justify them: the Gabor
envelope constants in ``m4_gabor.gabor``, the valid ridge-frequency range in
``m3_frequency.frequency``, and so on. Splitting them that way keeps each
stage readable on its own and avoids a configuration object that has to be
threaded through every function only to be ignored.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CalibrationConfig:
    """Shared Core Requirement 2 - Image Calibration."""

    # Common grid, as (width, height). The captures in this dataset are
    # 300 x 400, so this grid is lossless for them while still normalising any
    # differently sized input onto one comparable scale. Scaling is uniform
    # and the shorter side is padded, so aspect ratio is preserved.
    target_size: tuple = (300, 400)
    sensor_dpi: int = 500             # capture resolution of the source data


@dataclass(frozen=True)
class DetectionConfig:
    """Shared Core Requirement 3 - Object Detection."""

    min_ridge_area: float = 4.0       # discard ridge fragments below this area
    max_objects: int = 400            # cap on the ridge objects reported


@dataclass(frozen=True)
class Tunables:
    """The parameters a user can vary from the interface.

    Each one changes a decision the method has to make, and each has a
    defensible default that is documented next to the code that uses it. They
    are gathered here so that the interface can offer them as controls and so
    that a run can be reproduced from a single record of its settings.

    ``None`` means "decide automatically from the image", which is the default
    for the denoising strength.
    """

    # M1. Non-local means strength. None estimates it from the measured noise.
    denoise_strength: float = None
    # M2/M3. Block size w, in pixels. The paper uses 16.
    block_size: int = 16
    # M4. Gabor kernel size wg, and the width of its Gaussian envelope. The
    # paper uses 11 and 4.0. A wider envelope is more robust to noise but more
    # likely to invent ridges; a narrower one is the reverse.
    gabor_kernel: int = 11
    gabor_sigma: float = 4.0
    # M4. How far the finished mask is grown back at the print boundary.
    segment_grow: int = 4
    # M4. x-signature amplitude below which a region is beyond recovery.
    unrecoverable_amplitude: float = 1.9

    def replace(self, **changes):
        """A copy with some values changed, for the interface controls."""
        values = {f: getattr(self, f) for f in self.__dataclass_fields__}
        values.update(changes)
        return Tunables(**values)


# Ranges the interface offers for each tunable:
#   attribute -> (label, minimum, maximum, step, is_integer)
TUNABLE_CONTROLS = [
    ("gabor_kernel", "Gabor kernel size", 7, 25, 2, True),
    ("gabor_sigma", "Gabor envelope width", 2.0, 8.0, 0.5, False),
    ("block_size", "Block size", 8, 32, 8, True),
    ("denoise_strength", "Denoise strength", 0.0, 20.0, 1.0, False),
    ("segment_grow", "Boundary growth", 0, 16, 2, True),
    ("unrecoverable_amplitude", "Unrecoverable below", 0.0, 8.0, 0.5, False),
]


@dataclass(frozen=True)
class PipelineConfig:
    """Everything the end-to-end system needs outside the four stages."""

    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tunables: Tunables = field(default_factory=Tunables)


DEFAULT_CONFIG = PipelineConfig()

# The four member-owned modules of the Mode B system, in pipeline order. Used
# by the interface and the exported report so that the modular structure is
# visible in the output. No member names appear anywhere in the system.
MODULES = {
    "M1 Preprocessing":
        "padding detection -> switching median -> non-local means -> "
        "contrast stretch -> normalisation",
    "M2 Orientation":
        "gradient structure tensor -> block least-mean-square estimate -> "
        "doubled-angle low-pass",
    "M3 Ridge frequency":
        "oriented window -> x-signature -> peak spacing -> interpolation of "
        "invalid blocks -> low-pass",
    "M4 Region mask and Gabor":
        "block segmentation -> three-region classification -> Gabor bank "
        "tuned by orientation and frequency -> binarisation",
}
