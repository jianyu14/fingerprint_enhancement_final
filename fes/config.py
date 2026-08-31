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
class PipelineConfig:
    """Everything the end-to-end system needs outside the four stages."""

    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)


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
