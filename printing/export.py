"""
From a MosaicConfig to files that are ready to print:

    config, photo, layout = prepare_print(config, PrintOptions("A3"))
    renderer = build_renderer(config)
    mosaic = run_config(config, renderer, photo=photo, save=False)
    finish_print(mosaic, config, renderer, photo, layout)

The mosaic itself is made by the normal pipeline.
"""

import contextlib
import ctypes
import io
import os
import sys
from dataclasses import dataclass, replace

from PIL import Image

from mosaica.codebook.crops import SMALL_CROP
from mosaica.core.grid import gridded_size
from mosaica.core.photo import open_photo, photo_size
from mosaica.faces.detector import faces_in_file
from mosaica.faces.grid_plan import plan_grid
from mosaica.printing.files import save_pdf, save_png
from mosaica.printing.layout import MM_PER_INCH, crop_preview, paper_size, plan_print

# Fewer pixels of an original than this for every printed inch look soft from close by.
ENOUGH_DPI = 150
LOWEST_DPI, HIGHEST_DPI = 30, 1200  # so low only for a quick preview

# Memory needed, a bit more than measured: see docs/family_results.md
BYTES_PER_PIXEL = 10
OTHER_BYTES = 350_000_000
LONGEST_JPEG_SIDE = 65_500


@dataclass
class PrintOptions:
    paper: str = "A3"  # see paper_size() in layout.py
    orientation: str = "auto"
    fit: str = "crop"
    bleed: float = 0.0  # mm
    border: float = 10.0  # mm
    dpi: int = 300


def free_memory():
    """Bytes of memory that no program is using now. None if this computer does not tell."""
    if sys.platform != "win32":
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            return None

    class Status(ctypes.Structure):  # as Windows describes it: MEMORYSTATUSEX
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("free", ctypes.c_ulonglong)] + [(f"other{i}", ctypes.c_ulonglong) for i in range(5)]

    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.free


def check_size(page_pixels, dpi, free):
    """Raises ValueError, with advice, if this computer cannot make a page of this size now."""
    width, height = page_pixels
    needed = width * height * BYTES_PER_PIXEL + OTHER_BYTES
    if max(width, height) <= LONGEST_JPEG_SIDE and (free is None or needed <= free):
        return
    problem = f"this print has {width} x {height} = {width * height / 1e6:.0f} million pixels. "
    if max(width, height) > LONGEST_JPEG_SIDE:
        raise ValueError(problem + "That is too long for a picture file. Use a lower --dpi or a smaller paper")
    problem += f"Making it needs about {needed / 1e9:.2f} GB of free memory, and only {free / 1e9:.2f} GB is free now. "
    possible = int(dpi * (max(free - OTHER_BYTES, 0) / (needed - OTHER_BYTES)) ** 0.5) // 10 * 10
    if possible >= ENOUGH_DPI:
        raise ValueError(problem + f"Use --dpi {possible} or less, a smaller paper, or close other programs")
    raise ValueError(problem + "Close other programs, or use a smaller paper")


def prepare_print(config, options):
    """
    Plans the page, saves a preview of the crop, and chooses the grid. Returns
    (config for the pipeline, the cropped photo, the PrintLayout).
    """
    if not LOWEST_DPI <= options.dpi <= HIGHEST_DPI:
        raise ValueError(f"--dpi must be from {LOWEST_DPI} to {HIGHEST_DPI}")
    if not 0 <= options.bleed <= 20 or options.border < 0:
        raise ValueError("the bleed must be from 0 to 20 mm, and the border at least 0")
    size = photo_size(config.target_path)
    faces = None
    if config.use_faces:
        faces = faces_in_file(config.target_path, config.cache_dir if config.use_cache else None)
    layout = plan_print(size, faces, paper_size(options.paper), options.orientation, options.fit,
                        options.bleed, options.border, options.dpi)
    check_size(layout.page_pixels, options.dpi, free_memory())
    for message in layout.messages:
        print(f"[print] {message}")

    photo = open_photo(config.target_path)
    preview_path = f"{os.path.splitext(config.output_path)[0]}_crop.jpg"
    crop_preview(photo, layout).save(preview_path, quality=90)
    print(f"[print] preview of the crop -> {preview_path}")

    photo = photo.crop(layout.crop)
    config = replace(config, output_size=layout.mosaic_pixels, cut_off=layout.cut_off)
    config, messages = plan_grid(config, photo)
    for message in messages:
        print(f"[grid] {message}")

    # Draw each tile at least as large as it gets on the page. The pipeline cuts off what is too much.
    rows = gridded_size(*photo.size, config.tile_width, config.tile_height,
                        tiles_across=config.tiles_across)[1] // config.tile_height
    needed_width, needed_height = config.output_size[0] / config.tiles_across, config.output_size[1] / rows
    config.output_tile_width = 1
    while config.output_tile_size[0] < needed_width or config.output_tile_size[1] < needed_height:
        config.output_tile_width += 1
    return config, photo, layout


def prepare_preview(config, options):
    """
    Like prepare_print(), but for a small page where each tile has the size of a cell. Those
    tiles are needed anyway to choose them, so no others have to be cut. The grid is the same.
    """
    with contextlib.redirect_stdout(io.StringIO()):  # the same messages come again below
        tiny, _, layout = prepare_print(config, replace(options, dpi=LOWEST_DPI))
    rows = round(tiny.output_size[1] / (tiny.output_size[0] / tiny.tiles_across) * config.tile_width / config.tile_height)
    tile_size = max(tiny.output_size[0] / tiny.tiles_across / config.tile_width,
                    tiny.output_size[1] / rows / config.tile_height)
    dpi = int(LOWEST_DPI * 0.99 / tile_size)  # 0.99: rounding must not make a tile a pixel larger
    return prepare_print(config, replace(options, dpi=max(LOWEST_DPI, min(dpi, options.dpi))))


def whole_page(mosaic, layout):
    """The mosaic with its white border, if it has one."""
    if not layout.has_border:
        return mosaic
    page = Image.new("RGB", layout.page_pixels, "white")
    page.paste(mosaic, ((page.width - mosaic.width) // 2, (page.height - mosaic.height) // 2))
    return page


def finish_print(mosaic, config, renderer, photo, layout):
    """Saves the PNG and the PDF, and reports sizes in mm and originals that are too small."""
    page = whole_page(mosaic, layout)
    base = os.path.splitext(config.output_path)[0]
    save_png(page, f"{base}.png", layout.dpi)
    save_pdf(page, f"{base}.pdf", layout.paper, layout.bleed)
    print(f"[print] saved -> {base}.png and {base}.pdf")
    for message in report_sizes(config, renderer, photo, layout):
        print(f"[print] {message}")


def report_sizes(config, renderer, photo, layout, print_dpi=None):
    """
    Messages about the printed sizes, and about originals with too few pixels for them.
    print_dpi: if this is a preview, the DPI of the real print.
    """
    enough = min(ENOUGH_DPI, print_dpi or layout.dpi)
    mm_per_pixel = MM_PER_INCH / layout.dpi
    columns, _ = renderer.grid_size
    mosaic_width = config.output_size[0] * mm_per_pixel
    tile = mosaic_width / columns
    messages = [f"a normal tile is {tile:.1f} mm wide"
                + (f", a small one on a face {tile / 2:.1f} mm" if config.small_tile_areas else ", also on the faces")
                + (f", a starred photo {renderer.large_size * tile:.0f} mm" if renderer.large_photos else "")]

    def too_few(pixels, mm):
        return pixels / (mm / MM_PER_INCH) < enough

    if too_few(photo.width, mosaic_width):
        messages.append(f"warning: the main photo has only {photo.width * MM_PER_INCH / mosaic_width:.0f} pixels per inch at this "
                        f"size ({ENOUGH_DPI} or more is better), so the faint copy of it on top will be soft. The "
                        "tiles are not affected")
    small = [renderer.photos[large.photo] for large in renderer.large_photos
             if too_few(large.picture.info["original_width"], large.size * tile)]
    if small:
        messages.append(f"warning: too small to be sharp as a large starred photo: {', '.join(small)}")

    # The closest crop that could have been used has the fewest pixels.
    shape, part = config.tile_width / config.tile_height, SMALL_CROP if config.crops > 1 else 1
    small = []
    for name in renderer.photos:
        width, height = photo_size(os.path.join(config.codebook_dir, name))
        if too_few(part * min(width, height * shape), tile):
            small.append(name)
    if small:
        messages.append(f"warning: too small to be sharp even as a tile: {', '.join(small)}")
    return messages

