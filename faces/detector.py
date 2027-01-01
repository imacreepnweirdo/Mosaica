"""
Finds the faces in a photo.

It uses YuNet, a very small neural network (230 KB) that OpenCV runs on a
normal computer in about a tenth of a second. Knowing where the faces are helps
to cut tiles that do not go through a face, and to choose a grid that is fine
enough for the faces in the target.

Everything also works without it. If OpenCV or the model file is missing, the
functions here say so once and return None instead of a list of faces.
"""

import functools
import hashlib
import importlib.util
import os
from typing import NamedTuple

import numpy as np
from PIL import Image

from mosaica.codebook import cache
from mosaica.core.photo import PHOTO_LOADING_VERSION, open_photo
from mosaica.faces.fetch_model import MODEL_PATH

FACES_VERSION = 1  # raise this when find_faces() starts giving other answers; it is part of the cache name

MIN_SCORE = 0.7  # how sure YuNet must be, from 0 to 1. Below this, many "faces" are hands, flowers or dogs.

# YuNet sees faces that are about 10 to 300 pixels wide. So it gets a small copy
# of the photo to find big faces, and a large copy to find small ones.
SMALL_COPY, LARGE_COPY = 320, 1280  # longest side in pixels
WIDEST_FACE = 300

# YuNet's boxes leave out the ears. Rules like "a face needs about 15 tiles" were
# measured with faces marked by hand, and those boxes are this much bigger.
WIDER, HIGHER = 1.15, 1.05


class Face(NamedTuple):
    """A box around one face, as parts of the picture: 0 is the left or top edge, 1 the right or bottom edge."""

    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top


def head(face):
    """A bigger box with room for hair, ears and chin, as far as the photo goes."""
    return Face(max(0, face.left - 0.1 * face.width), max(0, face.top - 0.3 * face.height),
                min(1, face.right + 0.1 * face.width), min(1, face.bottom + 0.1 * face.height))


@functools.lru_cache  # remembers the answer, so the message is shown once and not for every photo
def can_find_faces():
    """Are OpenCV and the model there? If not, say how to get them."""
    if importlib.util.find_spec("cv2") is None:
        print("[faces] OpenCV is not installed, so faces are not detected. To install it:\n"
              "  pip install opencv-python-headless")
        return False
    if not os.path.exists(MODEL_PATH):
        print("[faces] the face model is missing, so faces are not detected. To download it (230 KB):\n"
              "  python -m mosaica.faces.fetch_model")
        return False
    return True


def find_faces(photo):
    """The faces in an RGB picture, widest first. None if faces cannot be detected here."""
    if not can_find_faces():
        return None

    found = _look(photo, SMALL_COPY) + _look(photo, LARGE_COPY)
    # Most faces are found in both copies. Keep the box YuNet is most sure about.
    faces = []
    for _, face in sorted(found, reverse=True):
        if all(shared_part(face, other) < 0.5 for other in faces):
            faces.append(face)
    return sorted(faces, key=lambda face: -face.width)


def faces_key(path):
    """The name of the cache entry with the faces in this file."""
    with open(path, "rb") as f:
        contents = hashlib.sha1(f.read()).hexdigest()
    return f"faces_{contents}_{FACES_VERSION}_{PHOTO_LOADING_VERSION}"


def faces_in_file(path, cache_dir=None, photo=None):
    """
    find_faces() for a photo file. The answer is kept in cache_dir, if given,
    under a name made from the file's contents.

    photo: the opened picture, if the caller already has it.
    """
    key = faces_key(path)
    faces = cache.load(cache_dir, key) if cache_dir else None
    if faces is None:
        faces = find_faces(photo or open_photo(path))
        if cache_dir and faces is not None:  # None means we could not look, so try again next time
            cache.save(cache_dir, key, faces)
    return faces


def shared_part(a, b):
    """How much of the smaller box is also covered by the other one, from 0 to 1."""
    width = min(a.right, b.right) - max(a.left, b.left)
    height = min(a.bottom, b.bottom) - max(a.top, b.top)
    if width <= 0 or height <= 0:
        return 0
    return width * height / min(a.width * a.height, b.width * b.height)


def _look(photo, longest_side):
    """Run YuNet once. Returns a list of (score, Face)."""
    import cv2  # only here, so that everything else works without OpenCV

    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # no warnings about graphics cards
    scale = min(1, longest_side / max(photo.size))
    small = photo.resize((round(photo.width * scale), round(photo.height * scale)), Image.LANCZOS)
    detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", small.size, score_threshold=MIN_SCORE)
    _, rows = detector.detect(np.asarray(small)[:, :, ::-1].copy())  # OpenCV wants blue, green, red

    found = []
    for left, top, width, height, *_, score in (rows if rows is not None else []):
        if width > WIDEST_FACE:
            continue  # too big to trust here; a real face this big is found in the small copy
        left, width = left - (WIDER - 1) / 2 * width, width * WIDER
        top, height = top - (HIGHER - 1) / 2 * height, height * HIGHER
        # A face at the edge of the picture can have a box that sticks out.
        face = Face(float(max(0, left) / small.width), float(max(0, top) / small.height),
                    float(min(1, (left + width) / small.width)), float(min(1, (top + height) / small.height)))
        found.append((float(score), face))
    return found
