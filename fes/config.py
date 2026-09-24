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

    # Common grid, as (width, height). The FVC databases differ in size -
    # FVC2004 DB1 is 640 x 480, DB2 328 x 364, DB3 300 x 480, DB4 288 x 384 -
    # so a common grid is what makes measurements comparable across them. It
    # is sized to the largest, and scaling is uniform with the shorter side
    # padded. Smaller captures can be enlarged; aspect ratio is preserved.
    target_size: tuple = (640, 480)
    # Nominal capture resolution. The true value per database comes from
    # fes.shared.dataset.capture_dpi, which knows that FVC2004 DB3 is 512 dpi
    # while the others are 500; this is the fallback for anything else.
    sensor_dpi: int = 500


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
    #
    # 15 and 3.0 rather than the paper's 11 and 4.0, because a tuning study
    # over nineteen fully specified settings on twelve captures spanning the
    # four sensors preferred an envelope of 3.0 on twelve of the twelve and a
    # kernel of 15 on eleven. A narrower envelope inside a wider window
    # follows the ridge where it curves while still covering a full period.
    gabor_kernel: int = 15
    gabor_sigma: float = 3.0
    # M4. How far the finished mask is grown back at the print boundary.
    #
    # 8 rather than 4. The segmentation is deliberately conservative, and at 4
    # it was leaving 10.9 per cent of the ridge visible in the capture outside
    # the mask. Growing to 8 brings that down to 9.1 and raises the share of
    # visible ridge that reaches the filter from 88.7 to 90.9 per cent, for
    # 1.1 points of ridge support. Beyond 8 the exchange turns bad: 16 buys
    # another 2.2 points of coverage for 2.6 of support.
    segment_grow: int = 8
    # M4. x-signature amplitude below which a region is beyond recovery.
    unrecoverable_amplitude: float = 2.5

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
    ("unrecoverable_amplitude", "Unrecoverable below", 0.0, 15.0, 0.5, False),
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
