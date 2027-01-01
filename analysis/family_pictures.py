"""
One comparison picture per family target: whole mosaics on top, every face
below with its width in tiles, one column per setting.

    python -m mosaica.analysis.family_pictures              # all 8 targets
    python -m mosaica.analysis.family_pictures --targets baby

Pictures go to results/family/compare/<target>.jpg.
"""

import argparse
import math
import os
from dataclasses import replace

from PIL import Image, ImageDraw, ImageFont

from mosaica.analysis.family_eval import CELL, FACE_BOXES, FAMILY_DIR, Setting, make_mosaic
from mosaica.analysis.family_targets import FAMILY_TARGETS, photo_path
from mosaica.core.overlay import add_overlay
from mosaica.core.photo import open_photo

DRAWN_WIDTH = 2400  # big enough to see the single tiles in the close-ups
COLUMN = 420
GAP = 12
TITLE_HEIGHT = 56
CAPTION_HEIGHT = 24

FACE_TILES = 15  # about how many tiles wide a face must be to recognise the person
RECOMMENDED = Setting(crops=7, across=100, shift=0.45, overlay=0.2, fill_order="random")

# Title -> setting. None is the photo itself.
COLUMNS = {
    "photo": None,
    "before: current defaults": Setting(across=None),
    "rough test": Setting(crops=7, across=80, shift=0.6, overlay=0.2),
    "recommended, without overlay": replace(RECOMMENDED, overlay=0),
    "recommended": RECOMMENDED,
}


def grid_for_faces(boxes):
    """How many tiles across it takes until the smallest face is FACE_TILES wide, rounded up to tens."""
    smallest = min(right - left for left, _, right, _ in boxes.values())
    across = round(FACE_TILES / smallest, 3)  # 0.7 - 0.6 is not exactly 0.1; 150.0000001 must not become 160
    return math.ceil(across / 10) * 10


def columns_for(name):
    """The usual columns, and a finer grid if the recommended one is too coarse for the smallest face."""
    columns = dict(COLUMNS)
    across = grid_for_faces(FACE_BOXES[name])
    if across > RECOMMENDED.across:
        columns["finer, for small faces"] = replace(RECOMMENDED, across=across)
    return columns


def picture_for(name, setting, photo, made):
    """
    Returns (picture, how many tiles across it has).

    made: the mosaics of earlier columns, without their overlay. A setting that
        differs only in the overlay does not have to be made again.
    """
    if setting is None:
        return photo, None

    plain = replace(setting, overlay=0)
    if plain not in made:
        tile_width = DRAWN_WIDTH // setting.across if setting.across else None
        made[plain], _ = make_mosaic(name, plain, tile_width=tile_width)
    picture = made[plain].copy()
    add_overlay(picture, photo, setting.overlay)
    return picture, setting.across or picture.width // CELL


def cut_face(picture, box, margin=0.25):
    """The face with a little space around it, or less than the whole face if margin is negative."""
    left, top, right, bottom = box
    extra_x, extra_y = margin * (right - left), margin * (bottom - top)
    return picture.crop((round(max(0, left - extra_x) * picture.width), round(max(0, top - extra_y) * picture.height),
                         round(min(1, right + extra_x) * picture.width), round(min(1, bottom + extra_y) * picture.height)))


def draw_column(title, setting, picture, tiles_across, boxes, photo):
    """
    One column: title, the whole picture, then the faces, one or two next to
    each other. Everything gets the shape it has in the photo, so that the rows
    of all columns line up: a mosaic can be half a tile higher or lower.
    """
    whole = picture.resize((COLUMN, round(COLUMN * photo.height / photo.width)), Image.LANCZOS)
    per_row = 1 if len(boxes) == 1 else 2
    width = (COLUMN - GAP * (per_row - 1)) // per_row
    faces = []
    for person, box in boxes.items():
        face_width = box[2] - box[0]
        if tiles_across:
            person += f": {face_width * tiles_across:.0f} tiles"
        # Of a face that fills the picture, show only the middle, or it is no close-up.
        margin = 0.25 if face_width < 0.5 else -0.25
        in_photo = cut_face(photo, box, margin)
        size = (width, round(width * in_photo.height / in_photo.width))
        faces.append((person, cut_face(picture, box, margin).resize(size, Image.LANCZOS)))

    face_rows = [faces[i:i + per_row] for i in range(0, len(faces), per_row)]
    row_heights = [CAPTION_HEIGHT + max(face.height for _, face in row) + GAP for row in face_rows]
    column = Image.new("RGB", (COLUMN, TITLE_HEIGHT + whole.height + sum(row_heights)), "white")
    draw = ImageDraw.Draw(column)
    draw.text((4, 4), title, fill="black", font=ImageFont.load_default(size=22))
    if setting:
        crops = "1 crop" if setting.crops == 1 else f"{setting.crops} crops"
        details = f"{crops}, {tiles_across} across, shift {setting.shift:g}, overlay {setting.overlay:g}"
        draw.text((4, 31), details, fill="dimgray", font=ImageFont.load_default(size=17))
    column.paste(whole, (0, TITLE_HEIGHT))

    y = TITLE_HEIGHT + whole.height
    for row, height in zip(face_rows, row_heights):
        for i, (caption, face) in enumerate(row):
            x = i * (width + GAP)
            draw.text((x + 4, y + 3), caption, fill="black", font=ImageFont.load_default(size=16))
            column.paste(face, (x, y + CAPTION_HEIGHT))
        y += height
    return column


def make_comparison(name, path):
    photo = open_photo(photo_path(FAMILY_TARGETS[name]))
    parts, made = [], {}
    for title, setting in columns_for(name).items():
        picture, tiles_across = picture_for(name, setting, photo, made)
        parts.append(draw_column(title, setting, picture, tiles_across, FACE_BOXES[name], photo))

    sheet = Image.new("RGB", (len(parts) * (COLUMN + GAP) - GAP, parts[0].height), "white")
    for i, part in enumerate(parts):
        sheet.paste(part, (i * (COLUMN + GAP), 0))
    sheet.save(path, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", choices=list(FAMILY_TARGETS), default=list(FAMILY_TARGETS))
    args = parser.parse_args()

    folder = os.path.join(FAMILY_DIR, "compare")
    os.makedirs(folder, exist_ok=True)
    for name in args.targets:
        make_comparison(name, os.path.join(folder, f"{name}.jpg"))
        print("saved", os.path.join(folder, f"{name}.jpg"), flush=True)


if __name__ == "__main__":
    main()
