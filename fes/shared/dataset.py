# Shared component: dataset loading and clean-reference lookup.
"""Reads fingerprint images and locates the clean twin of an altered image.

Directory layout:

    <root>/Real/<person>_<impression>.bmp                 clean reference
    <root>/Altered/Simple/<person>_<impression>_simple.bmp
    <root>/Altered/Medium/<person>_<impression>_medium.bmp
    <root>/Altered/Hard/<person>_<impression>_hard.bmp

Each altered image is a degraded copy of its clean twin: Simple adds Gaussian
noise, Medium adds noise and a 5 degree rotation, Hard adds dense impulse
noise and a 10 degree rotation. The ridge structure is not removed, only
obscured, which is why classical enhancement is the right tool here.

Being able to find the clean twin matters to the system and not only to the
evaluation: when a twin is available the interface can score the enhancement
against the true ridge structure instead of merely against the noisy input.

The dataset is never modified; nothing is written back.
"""

import os
import re
from typing import Dict, Optional

import cv2
import numpy as np

LEVELS = ("Simple", "Medium", "Hard")

_REAL = re.compile(r"^(?P<person>person\d+)_(?P<impression>\d+)\.bmp$", re.I)
_ALTERED = re.compile(
    r"^(?P<person>person\d+)_(?P<impression>\d+)"
    r"_(?P<level>simple|medium|hard)\.bmp$", re.I)

# person15 onward are the untouched, much smaller source images carrying
# structural damage (obliteration, central rotation, Z-cut). That is a
# different problem from noise degradation and is outside the stated scope.
NOISE_DEGRADED_MAX_PERSON = 14


def read_raw(path: str) -> np.ndarray:
    """Read any image file as 8-bit greyscale."""
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image


def parse_image_name(path: str) -> dict:
    """Identify an image from its file name.

    Returns {person, impression, level, kind} where kind is 'altered' or
    'real', or an empty dictionary if the name matches neither pattern.
    """
    name = os.path.basename(path)
    match = _ALTERED.match(name)
    if match:
        return {"person": match.group("person").lower(),
                "impression": match.group("impression"),
                "level": match.group("level").capitalize(),
                "kind": "altered"}
    match = _REAL.match(name)
    if match:
        return {"person": match.group("person").lower(),
                "impression": match.group("impression"),
                "level": "Real", "kind": "real"}
    return {}


def is_in_scope(path: str) -> bool:
    """Whether an image falls inside the noise-degraded scope of the system."""
    match = re.search(r"person(\d+)", os.path.basename(path), re.I)
    if not match:
        return True                    # an image from outside the dataset
    return int(match.group(1)) <= NOISE_DEGRADED_MAX_PERSON


def _index_real(root: str) -> Dict[str, str]:
    """Map 'person_impression' to the path of the clean reference image."""
    folder = os.path.join(root, "Real")
    index = {}
    if not os.path.isdir(folder):
        return index
    for name in os.listdir(folder):
        match = _REAL.match(name)
        if match:
            key = f"{match.group('person').lower()}_{match.group('impression')}"
            index[key] = os.path.join(folder, name)
    return index


def find_reference_for(image_path: str, root: str = None) -> Optional[str]:
    """Locate the clean twin of an altered image.

    The dataset root is inferred from the altered image's own location when it
    is not supplied, so the interface can find the twin from a single chosen
    file. Returns None when no twin exists.
    """
    info = parse_image_name(image_path)
    if not info or info["kind"] != "altered":
        return None
    key = f"{info['person']}_{info['impression']}"

    candidates = [root] if root else []
    # .../Altered/<Level>/file.bmp: the root is two directories up.
    level_dir = os.path.dirname(image_path)
    candidates.append(os.path.dirname(os.path.dirname(level_dir)))

    for candidate in candidates:
        if candidate and key in _index_real(candidate):
            return _index_real(candidate)[key]
    return None
