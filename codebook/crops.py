"""
Cuts several different tiles out of one photo.

A small tile of a whole photo is mostly background, and a customer has few
photos. Closer crops give the matcher more colors to choose from and show
faces bigger. Every crop still counts as the same photo: see Codebook.photo_of
in loader.py.

If it is known where the faces are, crops do not cut through them, and the
first crop shows all of them if they fit.
"""

import math

import numpy as np
from PIL import Image, ImageOps

from mosaica.core.color import color_difference
from mosaica.faces.detector import FACES_VERSION, head
from mosaica.faces.grid_plan import important_faces

CROPS_VERSION = 2  # raise this when make_crops() starts cutting in other places; it is part of the cache names

MAX_CROPS = 7  # the whole photo plus 6 closer ones
CLOSE_CROP = 0.6  # size of a close crop, as a part of the biggest crop that fits in the photo
SMALL_CROP = 0.45  # also tried when faces leave too little room for close crops
MIN_DIFFERENCE = 10.0  # crops closer than this in Lab look the same as a small tile
NEW_COLOR = 3.0  # the same for the average colors of two crops

# Where the close crops sit: 0 is the left or top edge, 1 the right or bottom.
# Most useful first, because people are usually in the middle or upper part.
WIDE_POSITIONS = [(0.5, 0), (0.5, 1), (0, 0), (1, 0), (0, 1), (1, 1)]
TALL_POSITIONS = [(0, 0.5), (1, 0.5), (0, 0), (1, 0), (0, 1), (1, 1)]

# Near faces, a crop may have to move. These are the places it can move to.
STEPS = [i / 20 for i in range(21)]
PLACES = [(x, y) for y in STEPS for x in STEPS]


def crops_key(crops, shape, use_faces):
    """The part of a cache name that says how the tiles were cut, so that old or other crops are never reused."""
    faces = f"faces{FACES_VERSION}" if use_faces else "nofaces"
    return f"crops{crops}_shape{shape:.3f}_v{CROPS_VERSION}_{faces}"


def shrink(image, side):
    """The image as side x side colors. 8 is roughly what is left of it in a small tile, 1 its average color."""
    return np.asarray(image.resize((side, side), Image.BOX))


def crop_size(photo, shape, part):
    """
    (width, height) in pixels of the biggest crop with this shape (width /
    height) that fits in the photo, or of a part of it.
    """
    width = min(photo.width, photo.height * shape)
    return round(part * width), round(part * width / shape)


def cut(photo, shape, part, place):
    """Cut out a crop. place: (0, 0) is the top left corner of the photo, (1, 1) the bottom right."""
    width, height = crop_size(photo, shape, part)
    left, top = round(place[0] * (photo.width - width)), round(place[1] * (photo.height - height))
    return photo.crop((left, top, left + width, top + height))


def faces_in_crops(photo, shape, part, faces):
    """
    What would a crop at each of the PLACES do to the faces? Gives three lists
    of numbers, one number per place: the total width of the faces that the
    crop cuts through, that it shows, and that it shows with the whole head.
    (Widths and not a count, because big faces matter more.)
    """
    size = crop_size(photo, shape, part)
    left_out = np.array([1 - size[0] / photo.width, 1 - size[1] / photo.height])
    left, top = (np.array(PLACES) * left_out).T
    right, bottom = (1 - (1 - np.array(PLACES)) * left_out).T

    def shows(box):
        return (left <= box.left) & (box.right <= right) & (top <= box.top) & (box.bottom <= bottom)

    was_cut, shown, with_head = np.zeros((3, len(PLACES)))
    for face in faces:
        out_of_sight = (face.right <= left) | (right <= face.left) | (face.bottom <= top) | (bottom <= face.top)
        was_cut += face.width * ~(shows(face) | out_of_sight)
        shown += face.width * shows(face)
        with_head += face.width * shows(head(face))
    return was_cut, shown, with_head


def safe_places(photo, shape, part, faces):
    """Where a close crop can go: every face is out of sight, or there with its whole head."""
    was_cut, shown, with_head = faces_in_crops(photo, shape, part, faces)
    return [place for i, place in enumerate(PLACES) if was_cut[i] == 0 and shown[i] == with_head[i]]


def cut_around_faces(photo, shape, faces):
    """
    The best single crop. Most important first: it cuts no face, shows as many
    as possible, with their whole heads, is big, and is near the middle.
    """
    choices = []
    for part in (1, 0.9, 0.8, 0.7, CLOSE_CROP):
        was_cut, shown, with_head = faces_in_crops(photo, shape, part, faces)
        for i, place in enumerate(PLACES):
            quality = (-was_cut[i], shown[i], with_head[i], part, -math.dist(place, (0.5, 0.5)))
            choices.append((quality, part, place))
    _, part, place = max(choices)
    return cut(photo, shape, part, place)


def cut_centered(photo, shape, faces):
    """
    For large photos: the biggest crop, with the faces as near to its middle as
    the photo allows. People in the background do not count for the middle. If
    this would cut through a face, the crop is the same as for the first tile.
    """
    if not faces:
        return cut(photo, shape, 1, (0.5, 0.5))

    heads = [head(face) for face in important_faces(faces)]
    middle_x = (min(box.left for box in heads) + max(box.right for box in heads)) / 2
    middle_y = (min(box.top for box in heads) + max(box.bottom for box in heads)) / 2
    width, height = crop_size(photo, shape, 1)
    left = min(max(round(middle_x * photo.width - width / 2), 0), photo.width - width)
    top = min(max(round(middle_y * photo.height - height / 2), 0), photo.height - height)
    for face in faces:
        face_box = (face.left * photo.width, face.top * photo.height, face.right * photo.width, face.bottom * photo.height)
        is_inside = left <= face_box[0] and top <= face_box[1] and face_box[2] <= left + width and face_box[3] <= top + height
        is_outside = face_box[2] <= left or face_box[3] <= top or left + width <= face_box[0] or top + height <= face_box[1]
        if not (is_inside or is_outside):
            return cut_around_faces(photo, shape, faces)
    return photo.crop((left, top, left + width, top + height))


def add_new_colors(crops, count, photo, min_side, shape, faces):
    """
    Close crops that all keep clear of the faces can be few and alike, and the
    colors of the mosaic suffer. Fill up with the crops, also smaller ones,
    whose average colors are the most different from those already there.
    """
    small = ImageOps.contain(photo, (200, 200))  # enough to compare average colors, and much faster
    choices = [(part, place) for part in (CLOSE_CROP, SMALL_CROP) if min(crop_size(photo, shape, part)) >= min_side
               for place in safe_places(photo, shape, part, faces)]
    colors = np.array([shrink(cut(small, shape, *choice), 1)[0, 0] for choice in choices])
    seen = [shrink(crop, 1)[0, 0] for crop in crops]

    while len(crops) < count and choices:
        newness = np.min([color_difference(colors, other) for other in seen], axis=0)
        best = newness.argmax()
        if newness[best] < NEW_COLOR:
            break
        crops.append(cut(photo, shape, *choices[best]))
        seen.append(colors[best])


def make_crops(photo, count, min_side=1, shape=1.0, faces=None):
    """
    Up to `count` pictures: the whole photo first, then closer crops that are
    clearly different from it and from each other.

    min_side: leave out close crops with a side smaller than this many pixels.
    shape: width / height of the tiles. Without faces, the whole photo is not
        cut here but in loader.py, which takes the middle part.
    faces: where the faces are (see faces/detector.py). None or an empty list:
        cut without looking.

    Nothing here depends on the tile's size, only on its shape. So tiles made
    for matching and bigger ones made for drawing come out in the same order.
    """
    faces = faces or []
    crops = [cut_around_faces(photo, shape, faces) if faces else photo]
    if count == 1 or min(crop_size(photo, shape, CLOSE_CROP)) < min_side:
        return crops

    places = safe_places(photo, shape, CLOSE_CROP, faces)
    seen = [shrink(cut(crops[0], shape, 1, (0.5, 0.5)), 8)]
    for wanted in WIDE_POSITIONS if photo.width >= photo.height else TALL_POSITIONS:
        if len(crops) == count or not places:
            break
        crop = cut(photo, shape, CLOSE_CROP, min(places, key=lambda place: math.dist(place, wanted)))
        colors = shrink(crop, 8)
        if all(color_difference(colors, other).mean() >= MIN_DIFFERENCE for other in seen):
            crops.append(crop)
            seen.append(colors)

    if faces:
        add_new_colors(crops, count, photo, min_side, shape, faces)
    return crops
