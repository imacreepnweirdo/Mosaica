"""
Cuts several different tiles out of one photo.

A small tile of a whole photo is mostly background, and a customer has few
photos. Closer crops give the matcher more colors to choose from and show
faces bigger. Every crop still counts as the same photo: see Codebook.photo_of
in loader.py.
"""

import numpy as np
from PIL import Image

from mosaica.core.color import color_difference

MAX_CROPS = 7  # the whole photo plus 6 closer ones
CLOSE_CROP = 0.6  # side of a close crop, as a part of the photo's shorter side
MIN_DIFFERENCE = 10.0  # crops closer than this in Lab look the same as a small tile

# Where the close crops sit: 0 is the left or top edge, 1 the right or bottom.
# Most useful first, because people are usually in the middle or upper part.
WIDE_POSITIONS = [(0.5, 0), (0.5, 1), (0, 0), (1, 0), (0, 1), (1, 1)]
TALL_POSITIONS = [(0, 0.5), (1, 0.5), (0, 0), (1, 0), (0, 1), (1, 1)]


def fingerprint(image):
    """The image as 8 x 8 colors: roughly what is left of it in a small tile."""
    return np.asarray(image.resize((8, 8), Image.BOX))


def centered_square(image):
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def make_crops(photo, count, min_side=1):
    """
    Up to `count` pictures: the whole photo first, then closer crops that are
    clearly different from it and from each other.

    The whole photo is not cut here, because loader.py does that when it knows
    the tile's shape. Nothing here depends on the tile size, so tiles made for
    matching and bigger ones made for drawing always come out in the same order.

    min_side: leave out close crops smaller than this many pixels.
    """
    crops = [photo]
    side = round(CLOSE_CROP * min(photo.size))
    if count == 1 or side < min_side:
        return crops

    seen = [fingerprint(centered_square(photo))]
    for x, y in WIDE_POSITIONS if photo.width >= photo.height else TALL_POSITIONS:
        if len(crops) == count:
            break
        left, top = round(x * (photo.width - side)), round(y * (photo.height - side))
        crop = photo.crop((left, top, left + side, top + side))
        colors = fingerprint(crop)
        if all(color_difference(colors, other).mean() >= MIN_DIFFERENCE for other in seen):
            crops.append(crop)
            seen.append(colors)
    return crops
