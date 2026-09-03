"""Fingerprint Enhancement System (Mode B).

An end-to-end system that restores ridge clarity in degraded fingerprint
images, after Hong, Wan and Jain (1998). Evaluated on the FVC databases with
no-reference quality metrics, because a live-scan capture has no clean
counterpart to compare against.

    fes.modules     the four member-owned modules (individual contribution)
    fes.pipeline    the team integration that chains them
    fes.shared      the shared core requirements: calibration, detection, data
    fes.evaluation  no-reference quality metrics and the reported experiments
    fes.reporting   PDF report and methodology flowchart
    fes.ui          the desktop application
"""

__version__ = "2.0"
