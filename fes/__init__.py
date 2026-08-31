"""Fingerprint Enhancement System (Mode B).

An end-to-end system that restores ridge clarity in noise-degraded fingerprint
images, after Hong, Wan and Jain (1998).

    fes.modules     the four member-owned modules (individual contribution)
    fes.pipeline    the team integration that chains them
    fes.shared      the shared core requirements: calibration, detection, data
    fes.evaluation  ground truth, metrics and the reported experiments
    fes.reporting   PDF report and methodology flowchart
    fes.ui          desktop application and video processing
"""

__version__ = "2.0"
