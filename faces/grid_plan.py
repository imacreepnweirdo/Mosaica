"""
Decides how many tiles wide a mosaic becomes. --tiles-across auto looks at the
faces in the target photo.

A face can be recognised when it is about 15 tiles wide (measured, see
docs/family_results.md). So a portrait can have big tiles, where the photos in
them are easy to see, and a group photo needs small ones.
"""

from dataclasses import dataclass, field
from typing import Optional

from mosaica.core.photo import photo_size
from mosaica.faces.detector import faces_in_file

TILES_PER_FACE = 16
FEWEST_ACROSS, MOST_ACROSS = 60, 120
WITHOUT_FACES = 100

# A face less than this part as wide as the widest one is somebody in the
# background. In the test photos, children next to a grown-up who is closer to
# the camera go down to 0.46; below 0.4 were a passer-by and a dog.
IMPORTANT = 0.4

# Sizes of a print in mm
A3_SHORT, A3_LONG = 297, 420
SIXTEEN_INCHES = 16 * 25.4


@dataclass
class GridPlan:
    """What plan_grid() decided."""

    tiles_across: Optional[int]  # None = one tile per tile_width pixels of the target
    messages: list = field(default_factory=list)  # the decision in words, for the customer


def important_faces(faces):
    """Leave out the tiny faces of people in the background."""
    widest = max((face.width for face in faces), default=0)
    return [face for face in faces if face.width >= IMPORTANT * widest]


def choose_tiles_across(faces):
    """
    faces: a list of Face, or None if nobody looked for them.
    Returns (tiles across, that decision in words).
    """
    if not faces:
        reason = "faces were not looked for" if faces is None else "no face was found"
        return WITHOUT_FACES, f"{WITHOUT_FACES} tiles across: {reason}"

    smallest = min(face.width for face in important_faces(faces))
    wanted = round(TILES_PER_FACE / smallest)
    across = min(max(wanted, FEWEST_ACROSS), MOST_ACROSS)
    limit = ", the fewest" if across > wanted else ", the most" if across < wanted else ""
    return across, (f"{across} tiles across{limit}: the smallest important face is {100 * smallest:.0f}% of the "
                    f"picture's width, which makes it {smallest * across:.0f} tiles wide")


def tile_sizes_in_print(photo_width, photo_height, tiles_across):
    """How wide one tile is in mm: (on an A3 page, on a print 16 inches wide)."""
    page_width, page_height = (A3_LONG, A3_SHORT) if photo_width > photo_height else (A3_SHORT, A3_LONG)
    width_on_a3 = min(page_width, page_height * photo_width / photo_height)  # the whole picture must fit
    return width_on_a3 / tiles_across, SIXTEEN_INCHES / tiles_across


def plan_grid(config):
    """Turn config.tiles_across into a number, and say why. A number that was asked for always stays."""
    if config.tiles_across is None:
        return GridPlan(None)

    size = photo_size(config.target_path)  # also gives a clear message if the photo cannot be used
    if config.tiles_across == "auto":
        faces = None
        if config.use_faces:
            faces = faces_in_file(config.target_path, config.cache_dir if config.use_cache else None)
        across, decision = choose_tiles_across(faces)
    else:
        across, decision = config.tiles_across, f"{config.tiles_across} tiles across, as asked"

    on_a3, on_wide_print = tile_sizes_in_print(*size, across)
    messages = [decision, f"one tile is {on_a3:.1f} mm wide on an A3 print and {on_wide_print:.1f} mm on a print "
                          "16 inches wide"]
    for message in messages:
        print(f"[grid] {message}")
    return GridPlan(across, messages)
