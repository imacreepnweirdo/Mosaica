"""
One comparison picture per family target: 100 tiles across against the grid
that --tiles-across auto chooses, and two other grids for groups with small
faces. Whole mosaics on top, then every face with its width in tiles, and last
a piece at the same scale for all, to see how clear the photos in the tiles are.

    python -m mosaica.analysis.family_pictures              # all 8 targets
    python -m mosaica.analysis.family_pictures --targets baby

Pictures go to results/family/compare_auto/<target>.jpg.
"""

import argparse
import os
from dataclasses import replace

from PIL import Image, ImageDraw, ImageFont

from mosaica.analysis.family_eval import AUTO, FACE_BOXES, FAMILY_DIR, HUNDRED, SMALL_FACES, make_mosaic
from mosaica.analysis.family_targets import FAMILY_TARGETS, photo_path
from mosaica.core.overlay import add_overlay
from mosaica.core.photo import open_photo

DRAWN_WIDTH = 3000  # big enough to see the single tiles in the close-ups
COLUMN = 420
GAP = 12
TITLE_HEIGHT = 56
CAPTION_HEIGHT = 24
PIECE = 0.12  # size of the piece in the last row, as a part of the picture's width


def columns_for(name):
    """Title -> setting. None is the photo itself."""
    columns = {"photo": None, "100 tiles across": HUNDRED, "auto": AUTO}
    if name in SMALL_FACES:
        columns["120, no small tiles"] = replace(HUNDRED, across=120)
        columns["170, no small tiles"] = replace(HUNDRED, across=170)
    return columns


def cut(picture, left, top, right, bottom):
    """Cut out a box that is given in parts of the picture, as far as the picture goes."""
    return picture.crop((round(max(0, left) * picture.width), round(max(0, top) * picture.height),
                         round(min(1, right) * picture.width), round(min(1, bottom) * picture.height)))


def cut_face(picture, box, margin):
    """The face with a little space around it, or less than the whole face if margin is negative."""
    left, top, right, bottom = box
    extra_x, extra_y = margin * (right - left), margin * (bottom - top)
    return cut(picture, left - extra_x, top - extra_y, right + extra_x, bottom + extra_y)


def cut_piece(picture, box):
    """A square piece around the chin. If the face has small tiles, it shows where they end."""
    left, _, right, bottom = box
    x, half_width, half_height = (left + right) / 2, PIECE / 2, PIECE / 2 * picture.width / picture.height
    return cut(picture, x - half_width, bottom - half_height, x + half_width, bottom + half_height)


def face_in_tiles(box, renderer):
    """How wide a face is, in words: "12 tiles", or "24 small tiles"."""
    columns, rows = (1 + max(position[side] for position in renderer.tile_at) for side in (0, 1))
    left, top, right, bottom = box
    middle = int((left + right) / 2 * columns), int((top + bottom) / 2 * rows)
    if middle in renderer.tile_at:
        return f"{(right - left) * columns:.0f} tiles"
    return f"{2 * (right - left) * columns:.0f} small tiles"


def draw_column(title, setting, photo, name):
    """
    One column: title, the whole picture, the faces, and a piece. Everything
    gets the shape it has in the photo, so that the rows of all columns line
    up: a mosaic can be half a tile higher or lower.
    """
    boxes = FACE_BOXES[name]
    picture, renderer, details = photo, None, ""
    if setting:
        picture, renderer = make_mosaic(name, replace(setting, overlay=0), drawn_width=DRAWN_WIDTH)
        add_overlay(picture, photo, setting.overlay)
        across = 1 + max(column for column, *_ in renderer.tile_at)
        details = f"{across} across, tiles are {16 * 25.4 / across:.1f} mm in a 16-inch-wide print"

    whole = picture.resize((COLUMN, round(COLUMN * photo.height / photo.width)), Image.LANCZOS)
    per_row = 1 if len(boxes) == 1 else 2
    width = (COLUMN - GAP * (per_row - 1)) // per_row
    faces = []
    for person, box in boxes.items():
        # Of a face that fills the picture, show only the middle, or it is no close-up.
        margin = 0.25 if box[2] - box[0] < 0.5 else -0.25
        in_photo = cut_face(photo, box, margin)
        size = (width, round(width * in_photo.height / in_photo.width))
        caption = f"{person}: {face_in_tiles(box, renderer)}" if setting else person
        faces.append((caption, cut_face(picture, box, margin).resize(size, Image.LANCZOS)))
    piece = cut_piece(picture, list(boxes.values())[0]).resize((COLUMN, COLUMN), Image.LANCZOS)

    rows = [faces[i:i + per_row] for i in range(0, len(faces), per_row)]
    rows.append([(f"{PIECE:.0%} of the width: {PIECE * 16 * 2.54:.1f} cm in a 16-inch-wide print", piece)])
    row_heights = [CAPTION_HEIGHT + max(image.height for _, image in row) + GAP for row in rows]
    column = Image.new("RGB", (COLUMN, TITLE_HEIGHT + whole.height + sum(row_heights)), "white")
    draw = ImageDraw.Draw(column)
    draw.text((4, 4), title, fill="black", font=ImageFont.load_default(size=22))
    draw.text((4, 31), details, fill="dimgray", font=ImageFont.load_default(size=16))
    column.paste(whole, (0, TITLE_HEIGHT))

    y = TITLE_HEIGHT + whole.height
    for row, height in zip(rows, row_heights):
        for i, (caption, image) in enumerate(row):
            x = i * (width + GAP)
            draw.text((x + 4, y + 3), caption, fill="black", font=ImageFont.load_default(size=16))
            column.paste(image, (x, y + CAPTION_HEIGHT))
        y += height
    return column


def make_comparison(name, path):
    photo = open_photo(photo_path(FAMILY_TARGETS[name]))
    columns = [draw_column(title, setting, photo, name) for title, setting in columns_for(name).items()]
    sheet = Image.new("RGB", (len(columns) * (COLUMN + GAP) - GAP, columns[0].height), "white")
    for i, column in enumerate(columns):
        sheet.paste(column, (i * (COLUMN + GAP), 0))
    sheet.save(path, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", choices=list(FAMILY_TARGETS), default=list(FAMILY_TARGETS))
    args = parser.parse_args()

    folder = os.path.join(FAMILY_DIR, "compare_auto")
    os.makedirs(folder, exist_ok=True)
    for name in args.targets:
        make_comparison(name, os.path.join(folder, f"{name}.jpg"))
        print("saved", os.path.join(folder, f"{name}.jpg"), flush=True)


if __name__ == "__main__":
    main()
