"""
Decides how many tiles wide a mosaic becomes, and where the tiles are smaller.

A face can be recognised when it is about 15 tiles wide (measured, see
docs/family_results.md). So a portrait can have big tiles, where the photos in
them are easy to see, and a group photo needs small ones. --tiles-across auto
chooses the grid from the faces in the target. Faces that are still too small
then get 2 x 2 smaller tiles in place of every normal one.
"""

import math
from dataclasses import replace

import numpy as np

from mosaica.core.grid import is_in_oval
from mosaica.core.photo import photo_size
from mosaica.faces.detector import Face, faces_in_file, find_faces, head

TILES_PER_FACE = 16  # what auto aims for
HEAD_GAP = 1 / 3  # large photos stay this far from a head, as a part of the face's width
ENOUGH_TILES = 15  # faces with fewer get smaller tiles
FEWEST_ACROSS, MOST_ACROSS = 100, 120
FEWEST_LARGER_TILES = 60  # with the "larger tiles" option: photos are easier to see, big faces are coarser
WITHOUT_FACES = 100

# A face less than this part as wide as the widest one is somebody in the
# background. In the test photos, children next to a grown-up who is closer to
# the camera go down to 0.46; below 0.4 were a passer-by and a dog.
IMPORTANT = 0.4

# Sizes of a print in mm
A3_SHORT, A3_LONG = 297, 420
SIXTEEN_INCHES = 16 * 25.4


def important_faces(faces):
    """Leave out the tiny faces of people in the background."""
    widest = max((face.width for face in faces), default=0)
    return [face for face in faces if face.width >= IMPORTANT * widest]


def choose_tiles_across(faces, larger_tiles=False):
    """
    faces: a list of Face, or None if nobody looked for them.
    larger_tiles: allow down to 60 tiles across instead of 100.
    Returns (tiles across, that decision in words).
    """
    if not faces:
        reason = "faces were not looked for" if faces is None else "no face was found"
        return WITHOUT_FACES, f"{WITHOUT_FACES} tiles across: {reason}"

    smallest = min(face.width for face in important_faces(faces))
    wanted = round(TILES_PER_FACE / smallest)
    fewest = FEWEST_LARGER_TILES if larger_tiles else FEWEST_ACROSS
    across = min(max(wanted, fewest), MOST_ACROSS)
    limit = ", the fewest" if across > wanted else ", the most" if across < wanted else ""
    return across, (f"{across} tiles across{limit}: the smallest important face is {100 * smallest:.0f}% of the "
                    f"picture's width, which makes it {smallest * across:.0f} tiles wide")


def tile_sizes_in_print(photo_width, photo_height, tiles_across):
    """How wide one tile is in mm: (on an A3 page, on a print 16 inches wide)."""
    page_width, page_height = (A3_LONG, A3_SHORT) if photo_width > photo_height else (A3_SHORT, A3_LONG)
    width_on_a3 = min(page_width, page_height * photo_width / photo_height)  # the whole picture must fit
    return width_on_a3 / tiles_across, SIXTEEN_INCHES / tiles_across


def choose_small_tiles(faces, across):
    """
    Returns (areas where the tiles must be smaller, messages about them). The
    areas are boxes around every important face that is still too small.
    """
    small = [face for face in important_faces(faces) if face.width * across < ENOUGH_TILES]
    if not small:
        return (), []
    messages = [f"{len(small)} {'face' if len(small) == 1 else 'faces'} would be less than {ENOUGH_TILES} tiles "
                "wide, so there the tiles are half as wide"]

    narrowest = min(face.width for face in small)
    small_tiles = 2 * across * narrowest
    if small_tiles < ENOUGH_TILES:
        messages.append(
            f"warning: even so, the smallest face is only {small_tiles:.0f} of these small tiles wide and will be hard to "
            f"recognise. Crop the photo closer to the people, to {100 * small_tiles / ENOUGH_TILES:.0f}% of its width "
            f"or less, or make a larger print with at least {math.ceil(ENOUGH_TILES / 2 / narrowest)} tiles across")
    return tuple(head(face) for face in small), messages


def cells_on_faces(columns, rows, faces, cell_width, cell_height):
    """
    Which cells show a face? An array [row, column] with True for every cell that
    touches a face, or has its middle on the head around it.

    faces: boxes as parts of the picture. cell_width, cell_height: also as parts.
    """
    left, top = np.arange(columns) * cell_width, np.arange(rows)[:, None] * cell_height
    on_face = np.zeros((rows, columns), dtype=bool)
    for face in faces or ():
        on_face |= ((left < face.right) & (left + cell_width > face.left)
                    & (top < face.bottom) & (top + cell_height > face.top))
        on_face |= is_in_oval(left + cell_width / 2, top + cell_height / 2, head(face))
    return on_face


def hair(face, shape):
    """
    A box with room for a bun or ponytails. Bigger than head(), because somebody who
    looks down has a low face box: on family_bench, the girl's hair needs all of this.
    """
    return Face(face.left - 0.4 * face.width, face.top - 0.6 * face.width * shape,
                face.right + 0.4 * face.width, face.bottom + 0.1 * face.height)


def cells_near_heads(columns, rows, faces, cell_width, cell_height, shape):
    """
    Which cells must stay free of large photos? Like cells_on_faces(), but True for every
    cell on a head, hair included, or closer to it than HEAD_GAP times the face's width.

    shape: width / height of the picture, to measure the same distance across and down.
    """
    left, top = np.arange(columns) * cell_width, np.arange(rows)[:, None] * cell_height
    near = np.zeros((rows, columns), dtype=bool)
    for face in faces or ():
        box = hair(face, shape)
        across = np.maximum(0, np.maximum(box.left - (left + cell_width), left - box.right))
        down = np.maximum(0, np.maximum(box.top - (top + cell_height), top - box.bottom)) / shape
        near |= np.hypot(across, down) < HEAD_GAP * face.width
    return near


def plan_grid(config, photo=None):
    """
    Returns the config with tiles_across as a number, and small_tile_areas and
    target_faces filled in, and a list of messages that explain it to the customer.

    A number of tiles always stays; only "auto" looks at the faces.

    photo: the opened target, if the caller already has it. Then the file is
        not read, and nothing about it is kept in the cache. The web page uses
        this, because it promises to delete what people upload.
    """
    # photo_size() also gives a clear message if the photo cannot be used
    size = photo.size if photo else photo_size(config.target_path)
    is_auto = config.tiles_across == "auto"
    split_faces = is_auto if config.split_faces is None else config.split_faces

    faces = None
    if config.use_faces and (is_auto or split_faces or config.mode == "photo"):
        faces = find_faces(photo) if photo else faces_in_file(
            config.target_path, config.cache_dir if config.use_cache else None)
    config = replace(config, target_faces=None if faces is None else tuple(faces))
    about_large_photos = []
    if config.photo_list and faces is None:
        about_large_photos = ["faces were not looked for, so check that no large photo covers one"]
    if config.tiles_across is None:
        return config, about_large_photos

    if is_auto:
        across, decision = choose_tiles_across(faces, config.larger_tiles)
    else:
        across, decision = config.tiles_across, f"{config.tiles_across} tiles across, not chosen from the faces"
    areas, about_small_faces = choose_small_tiles(faces, across) if split_faces and faces else ((), [])

    on_a3, on_wide_print = tile_sizes_in_print(*size, across)
    print_sizes = (f"one tile is {on_a3:.1f} mm wide on an A3 print and {on_wide_print:.1f} mm on a print "
                   "16 inches wide")
    return replace(config, tiles_across=across, small_tile_areas=areas), [
        decision, *([] if config.output_size else [print_sizes]), *about_small_faces, *about_large_photos]
