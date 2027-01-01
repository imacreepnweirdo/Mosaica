"""
Tries the whole product on one family's photos, in one folder:

    python -m mosaica.printing.real_test D:\\mosaica_private

The folder needs main.jpg (or .heic, .png, ...), a folder named photos, and
maybe photos.json with the order and the stars. Everything that is made from
the photos, also the cache, stays inside that folder, in "output" and "cache":

- A3.pdf and A3.png, ready to print
- A4_test_sheet.pdf: the same face at its real size with 60, 100 and 120 tiles across

Print the test sheet at 100% ("actual size"), and check its ruler.
"""

import argparse
import os

from PIL import Image, ImageDraw, ImageFont

from mosaica.codebook.scanner import SUPPORTED_EXTENSIONS
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.photo import PhotoError
from mosaica.core.pipeline import run_config
from mosaica.faces.detector import Face
from mosaica.faces.grid_plan import important_faces
from mosaica.printing.export import PrintOptions, finish_print, prepare_print
from mosaica.printing.files import save_pdf, save_png
from mosaica.printing.layout import MM_PER_INCH, PAPERS
from mosaica.rendering.large_photos import numbered_preview

GRIDS = (60, 100, 120)
SHEET = tuple(reversed(PAPERS["A4"]))  # landscape
SAMPLE = (88, 150)  # mm, of each of the three pieces
TOP = 22  # mm above them


def find_photos(folder):
    """Returns (main photo, photos folder, photo list or None), or raises ValueError with what is missing."""
    mains = [os.path.join(folder, name) for name in (os.listdir(folder) if os.path.isdir(folder) else [])
             if os.path.splitext(name)[0].lower() == "main" and name.lower().endswith(SUPPORTED_EXTENSIONS)]
    photos = os.path.join(folder, "photos")
    if len(mains) != 1 or not os.path.isdir(photos):
        raise ValueError(f"{folder} must contain one main photo, such as main.jpg, and a folder named photos")
    photo_list = os.path.join(folder, "photos.json")
    return mains[0], photos, photo_list if os.path.exists(photo_list) else None


def make(config, options):
    config, photo, layout = prepare_print(config, options)
    renderer = build_renderer(config)
    return run_config(config, renderer, photo=photo, save=False), config, renderer, photo, layout


def face_sample(mosaic, config, dpi):
    """The piece of the mosaic around its widest face, at real size. The same place for every grid."""
    faces = important_faces(config.target_faces or [])
    face = max(faces, key=lambda face: face.width) if faces else Face(0.5, 0.5, 0.5, 0.5)
    size = [min(round(side / MM_PER_INCH * dpi), whole) for side, whole in zip(SAMPLE, mosaic.size)]
    middle = (face.left + face.right) / 2 * mosaic.width, (face.top + face.bottom) / 2 * mosaic.height
    left, top = (min(max(round(middle[i] - size[i] / 2), 0), mosaic.size[i] - size[i]) for i in (0, 1))
    return mosaic.crop((left, top, left + size[0], top + size[1]))


def draw_sheet(samples, dpi):
    """samples: (text lines, picture) for each grid."""
    def px(mm):
        return round(mm / MM_PER_INCH * dpi)

    sheet = Image.new("RGB", (px(SHEET[0]), px(SHEET[1])), "white")
    draw = ImageDraw.Draw(sheet)
    large, small = ImageFont.load_default(size=px(4.5)), ImageFont.load_default(size=px(3.2))
    gap = (SHEET[0] - len(samples) * SAMPLE[0]) / (len(samples) + 1)
    for i, ((title, details), picture) in enumerate(samples):
        left = gap + i * (SAMPLE[0] + gap)
        draw.text((px(left), px(TOP - 11)), title, fill="black", font=large)
        draw.text((px(left), px(TOP - 5)), details, fill="black", font=small)
        sheet.paste(picture, (px(left), px(TOP)))

    # A ruler, because many printers make a page a little smaller unless told not to.
    left, y = gap, TOP + SAMPLE[1] + 12
    for mm in range(0, 101):
        length = 5 if mm % 10 == 0 else 2
        draw.line((px(left + mm), px(y), px(left + mm), px(y - length)), fill="black", width=2)
    draw.line((px(left), px(y), px(left + 100), px(y)), fill="black", width=3)
    draw.text((px(left + 104), px(y - 4)), "This ruler must be exactly 100 mm long. If not, print again at 100% "
              "(\"actual size\").", fill="black", font=small)
    return sheet


def real_test(folder, paper="A3", bleed=0.0, dpi=300):
    main_photo, photos, photo_list = find_photos(folder)
    output = os.path.join(folder, "output")
    os.makedirs(output, exist_ok=True)
    options = PrintOptions(paper, bleed=bleed, dpi=dpi)

    def config_for(name, **changes):
        return MosaicConfig("photo", main_photo, os.path.join(output, name), codebook_dir=photos,
                            photo_list=photo_list, cache_dir=os.path.join(folder, "cache"), **changes)

    mosaic, config, renderer, photo, layout = make(config_for(f"{paper}.png"), options)
    finish_print(mosaic, config, renderer, photo, layout)
    if renderer.large_photos:
        numbered_preview(mosaic, renderer.large_photos, *renderer.grid_size).save(
            os.path.join(output, f"{paper}_numbered.jpg"), quality=90)

    samples = {}
    for across in (config.tiles_across, *GRIDS):
        if across in samples:
            continue
        if across != config.tiles_across:
            # split_faces: as "auto" does, smaller tiles on faces that need them
            mosaic, config_now, *_ = make(config_for(f"{paper}.png", tiles_across=across, split_faces=True), options)
        else:
            config_now = config
        tile = config_now.output_size[0] / across / dpi * MM_PER_INCH
        on_faces = f", {tile / 2:.1f} mm on small faces" if config_now.small_tile_areas else ""
        samples[across] = ((f"{across} tiles across", f"tiles are {tile:.1f} mm wide{on_faces}"),
                           face_sample(mosaic, config_now, dpi))
    sheet = draw_sheet([samples[across] for across in GRIDS], dpi)
    path = os.path.join(output, "A4_test_sheet")
    save_png(sheet, f"{path}.png", dpi)
    save_pdf(sheet, f"{path}.pdf", SHEET, 0)
    print(f"[print] test sheet -> {path}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--print-size", default="A3")
    parser.add_argument("--bleed", type=float, default=0.0, metavar="MM")
    args = parser.parse_args()
    try:
        real_test(args.folder, args.print_size, args.bleed)
    except PhotoError as error:
        parser.error(f"the main photo cannot be used: {error}")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
