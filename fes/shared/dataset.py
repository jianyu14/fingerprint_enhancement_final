# Shared component: FVC fingerprint database loading.
"""Reads fingerprint images from the FVC databases.

Source
------
The Fingerprint Verification Competition databases (FVC2000, FVC2002 and
FVC2004 - there is no FVC2001 or FVC2003) are the standard public benchmark
for fingerprint algorithms. Each competition published four databases, and
each database has a set A of 800 images and a freely distributed set B of 80
images from ten subjects, eight impressions each.

    <root>/<database>/<subject>_<impression>.tif

for example ``FVC2004/DB1_B/101_1.tif`` through ``110_8.tif``.

These are real captures from live-scan sensors. They carry the degradations
that occur in practice - dry and wet fingers, partial contact, uneven
pressure, sensor noise and residue - rather than degradations added
afterwards. Nothing in this module synthesises noise, and nothing in the
system does.

What this means for evaluation
------------------------------
There is NO clean reference image for an FVC capture. Each image is simply
what the sensor recorded, so there is no undegraded counterpart to compare an
enhanced result against. Full-reference measures - PSNR, SSIM, MSE, and any
score computed against a ground-truth mask or ridge map - are therefore not
applicable and are not implemented anywhere in this system. Quality is
measured with no-reference metrics instead; see ``fes.evaluation.quality``.

FVC also publishes no difficulty labels. Images are not marked easy, medium or
hard, and this module does not invent such labels. Where a grouping by quality
is needed it is derived from a measured score; see
``fes.evaluation.experiments.rank_by_quality``.
"""

import os
import re
from typing import Dict, List, Optional

import cv2
import numpy as np

# FVC set-B images are named <subject>_<impression>, subjects 101-110 and
# impressions 1-8, stored as 8-bit greyscale TIFF.
_IMAGE = re.compile(r"^(?P<subject>\d+)_(?P<impression>\d+)\.tif{1,2}$", re.I)

# A database folder is conventionally named DB<n>_<set>, e.g. DB1_B.
_DATABASE = re.compile(r"^DB(?P<index>\d+)_(?P<set>[AB])$", re.I)

IMAGE_EXTENSIONS = (".tif", ".tiff", ".bmp", ".png", ".jpg", ".jpeg")

# Capture resolution of each FVC2004 database, from the competition's own
# published description. DB3 was captured with a thermal sweeping sensor at
# 512 dpi; the others are 500 dpi. DB4 is synthetic, generated with SFinGe,
# and is flagged so a run using it can say so.
DATABASE_INFO = {
    "DB1_B": {"dpi": 500, "sensor": "optical", "synthetic": False},
    "DB2_B": {"dpi": 500, "sensor": "optical", "synthetic": False},
    "DB3_B": {"dpi": 512, "sensor": "thermal sweeping", "synthetic": False},
    "DB4_B": {"dpi": 500, "sensor": "synthetic (SFinGe)", "synthetic": True},
}
DEFAULT_DPI = 500


def read_raw(path: str) -> np.ndarray:
    """Read an image file as 8-bit greyscale.

    FVC images are already single-channel 8-bit TIFF, but reading through
    ``IMREAD_GRAYSCALE`` keeps the loader usable for any other greyscale
    format a user might select from the interface.
    """
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image


def parse_image_name(path: str) -> dict:
    """Identify an FVC image from its file name.

    Returns {subject, impression, database} where the database is the name of
    the containing folder, or an empty dictionary if the name does not follow
    the FVC convention.
    """
    match = _IMAGE.match(os.path.basename(path))
    if not match:
        return {}
    return {
        "subject": match.group("subject"),
        "impression": match.group("impression"),
        "database": os.path.basename(os.path.dirname(os.path.abspath(path))),
    }


def database_of(path: str) -> str:
    """Name of the database folder an image belongs to."""
    return parse_image_name(path).get("database", "")


def capture_dpi(path_or_database: str) -> int:
    """Capture resolution in dots per inch for an image or database name.

    The value matters because the valid ridge-frequency range is defined per
    resolution, so a 512 dpi database is not interchangeable with a 500 dpi
    one without being accounted for.
    """
    name = os.path.basename(str(path_or_database).rstrip("/\\"))
    if _IMAGE.match(name):
        name = database_of(path_or_database)
    return DATABASE_INFO.get(name.upper(), {}).get("dpi", DEFAULT_DPI)


def describe_database(name: str) -> str:
    """One-line description of a database, for the interface and reports."""
    info = DATABASE_INFO.get(name.upper())
    if not info:
        return name
    tag = " (synthetically generated)" if info["synthetic"] else ""
    return f"{name}: {info['sensor']} sensor, {info['dpi']} dpi{tag}"


def list_databases(root: str) -> List[str]:
    """Database folder names directly under ``root``, in order.

    A folder counts as a database if it matches the DB<n>_<set> convention or
    simply contains images, so a user's own folder of captures also works.
    """
    if not os.path.isdir(root):
        return []
    found = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        if _DATABASE.match(name) or list_images(path):
            found.append(name)
    return found


def list_images(folder: str) -> List[str]:
    """Every image in one folder, sorted by subject then impression.

    Sorting is numeric rather than lexical, so impression 10 follows 9 rather
    than 1, should a database ever carry more than nine impressions.
    """
    if not os.path.isdir(folder):
        return []
    entries = []
    for name in os.listdir(folder):
        if not name.lower().endswith(IMAGE_EXTENSIONS):
            continue
        match = _IMAGE.match(name)
        key = ((int(match.group("subject")), int(match.group("impression")))
               if match else (10 ** 9, name))
        entries.append((key, os.path.join(folder, name)))
    return [path for _key, path in sorted(entries, key=lambda e: e[0])]


def collect(root: str, databases: Optional[List[str]] = None) -> List[str]:
    """Every image across the requested databases under ``root``.

    ``root`` may be a single database folder or a parent holding several, so
    both a whole FVC year and one database can be pointed at directly.
    """
    if os.path.isdir(root) and list_images(root) and not list_databases(root):
        return list_images(root)                 # root is itself a database

    wanted = databases or list_databases(root)
    paths = []
    for name in wanted:
        paths.extend(list_images(os.path.join(root, name)))
    return paths


def summarise(root: str) -> Dict[str, int]:
    """Image count per database, for reporting what a run covered."""
    return {name: len(list_images(os.path.join(root, name)))
            for name in list_databases(root)}
