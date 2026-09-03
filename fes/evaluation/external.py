# Evaluation - optional hooks into the NIST fingerprint tools.
"""Runs NFIQ 2.0 and MINDTCT when they are installed, and skips when not.

Neither tool is a dependency of this system. Both are external programs
distributed by NIST, and nothing here installs, bundles or requires them: if
the executable is not on the PATH the hook reports that it was skipped and the
run continues. This keeps the system's classical pipeline self-contained while
still allowing an independent, standardised quality figure to be quoted where
the tools happen to be available.

    NFIQ 2.0   ISO/IEC 29794-4 fingerprint image quality, 0-100, higher better
    MINDTCT    NBIS minutiae detector, reports how many minutiae were found

Both are run on the image BEFORE and AFTER enhancement, so the comparison is
the change each produces.

To enable them, install NIST Biometric Image Software (NBIS) for MINDTCT and
NFIQ 2 from the NIST repository, and ensure ``mindtct`` and ``nfiq2`` are on
the PATH. The system prints which were found when a run starts.
"""

import os
import shutil
import subprocess
import tempfile

import cv2

NFIQ2_COMMAND = "nfiq2"
MINDTCT_COMMAND = "mindtct"

# Direction of improvement, printed alongside the values like the built-in
# metrics so the two sets read the same way.
DIRECTION = {
    "nfiq2": "higher is better",
    "minutiae_count": "higher is better, up to a point",
}

_TIMEOUT = 60           # seconds; these tools are fast, a hang means trouble


def available():
    """Which external tools can be found on the PATH."""
    return {
        "nfiq2": shutil.which(NFIQ2_COMMAND) is not None,
        "mindtct": shutil.which(MINDTCT_COMMAND) is not None,
    }


def report_availability():
    """Print what was found, so a run states plainly what it could measure."""
    found = available()
    for name, present in found.items():
        if present:
            print(f"  {name}: found, will be reported")
        else:
            print(f"  {name}: not installed, skipping "
                  f"(optional - install NBIS to enable)")
    return found


def _as_temp_png(image):
    """Write an image to a temporary file for a tool that reads from disk."""
    handle, path = tempfile.mkstemp(suffix=".png")
    os.close(handle)
    cv2.imwrite(path, image)
    return path


def nfiq2_score(image):
    """NFIQ 2.0 quality score in 0-100, or None if the tool is unavailable.

    A failure to run is reported as None rather than raised, because an
    optional hook must never be able to stop an evaluation.
    """
    if shutil.which(NFIQ2_COMMAND) is None:
        return None
    path = _as_temp_png(image)
    try:
        finished = subprocess.run(
            [NFIQ2_COMMAND, "-i", path], capture_output=True, text=True,
            timeout=_TIMEOUT, check=False)
        for token in reversed(finished.stdout.replace(",", " ").split()):
            try:
                value = float(token)
            except ValueError:
                continue
            if 0.0 <= value <= 100.0:
                return value
        return None
    except (subprocess.SubprocessError, OSError):
        return None
    finally:
        os.unlink(path)


def minutiae_count(image):
    """Number of minutiae MINDTCT detects, or None if unavailable.

    MINDTCT writes a set of files beside an output stem; the ``.min`` file
    lists the detected minutiae, one per line after a header.
    """
    if shutil.which(MINDTCT_COMMAND) is None:
        return None
    path = _as_temp_png(image)
    stem = os.path.splitext(path)[0] + "_mindtct"
    try:
        subprocess.run([MINDTCT_COMMAND, path, stem], capture_output=True,
                       text=True, timeout=_TIMEOUT, check=False)
        listing = stem + ".min"
        if not os.path.exists(listing):
            return None
        with open(listing, "r", encoding="utf-8", errors="ignore") as handle:
            lines = [line for line in handle if line.strip()]
        # The first line is a count header; the remainder are the minutiae.
        return max(len(lines) - 1, 0)
    except (subprocess.SubprocessError, OSError):
        return None
    finally:
        os.unlink(path)
        for suffix in (".min", ".brw", ".dm", ".hcm", ".lcm", ".lfm", ".qm",
                       ".xyt"):
            leftover = stem + suffix
            if os.path.exists(leftover):
                os.unlink(leftover)


def before_after(original, enhanced):
    """Both external measures before and after enhancement.

    Returns an empty dictionary when neither tool is installed, so a caller
    can merge it into a result row unconditionally.
    """
    row = {}
    found = available()
    if found["nfiq2"]:
        before = nfiq2_score(original)
        after = nfiq2_score(enhanced)
        row["nfiq2_before"] = before
        row["nfiq2_after"] = after
        if before is not None and after is not None:
            row["nfiq2_delta"] = after - before
    if found["mindtct"]:
        before = minutiae_count(original)
        after = minutiae_count(enhanced)
        row["minutiae_before"] = before
        row["minutiae_after"] = after
        if before is not None and after is not None:
            row["minutiae_delta"] = after - before
    return row
