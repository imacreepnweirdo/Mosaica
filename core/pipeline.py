"""
The one pipeline every mosaic mode runs through. Modes differ only in which
Renderer gets passed in — this function has no idea whether it's making a
color-block mosaic or a photo mosaic.

If a renderer exposes render_batch() (PhotoTileRenderer does), the pipeline
uses it instead of calling render() once per cell. This matters most when
the underlying matcher does something expensive per image (a CNN forward
pass) — processing many cells per call is far more efficient than one call
per cell. Renderers without render_batch() (ColorBlockRenderer) fall back to
the simple per-cell path automatically; nothing about them needs to change.
"""

import math

import numpy as np
from PIL import Image

from mosaica.core import grid
from mosaica.core.overlay import add_overlay
from mosaica.core.photo import open_photo, photo_size
from mosaica.faces.grid_plan import cells_near_heads, cells_on_faces

DEFAULT_BATCH_SIZE = 128
DEFAULT_MAX_OUTPUT_PIXELS = 100_000_000  # 100 megapixels needs about 300 MB of memory


class OutputTooLargeError(ValueError):
    """The finished picture would have an unreasonable number of pixels."""


def plan_output_size(target_path, tile_width, tile_height, enlargement=1, output_tile_size=None,
                     max_output_pixels=DEFAULT_MAX_OUTPUT_PIXELS, tiles_across=None):
    """
    Work out the finished picture's (width, height) without making it.
    Raises OutputTooLargeError if that is more than max_output_pixels.
    """
    target_size = grid.gridded_size(*photo_size(target_path), tile_width, tile_height, enlargement, tiles_across)
    columns, rows = grid.grid_dimensions(*target_size, tile_width, tile_height)
    if columns == 0 or rows == 0:
        raise ValueError("the target is smaller than one cell; use a smaller cell size or --enlargement")

    out_tile_width, out_tile_height = output_tile_size or (tile_width, tile_height)
    width, height = columns * out_tile_width, rows * out_tile_height

    if width * height > max_output_pixels:
        raise OutputTooLargeError(
            f"the mosaic would be {width} x {height} = {width * height / 1e6:.0f} megapixels, over the limit of "
            f"{max_output_pixels / 1e6:.0f}. Use a smaller output tile, fewer tiles across or less enlargement, "
            f"or raise the limit.")
    return width, height


def run_config(config, renderer, **options):
    """
    run_mosaic() with everything a MosaicConfig says, so that no option can be
    forgotten in one of the places that make mosaics.

    options: what is not about the look: batch_size, max_output_pixels, progress, photo, save.
    """
    if config.tiles_across == "auto":
        raise ValueError("plan_grid() in faces/grid_plan.py must turn \"auto\" into a number first")
    return run_mosaic(config.target_path, config.output_path, renderer, config.tile_width, config.tile_height,
                      config.enlargement, output_tile_size=config.output_tile_size,
                      tiles_across=config.tiles_across, overlay=config.overlay,
                      fill_order=config.fill_order, seed=config.seed,
                      small_tile_areas=config.small_tile_areas, target_faces=config.target_faces,
                      output_size=config.output_size, cut_off=config.cut_off, **options)


def run_mosaic(target_path, output_path, renderer, tile_width, tile_height, enlargement=1,
               batch_size=DEFAULT_BATCH_SIZE, output_tile_size=None,
               max_output_pixels=DEFAULT_MAX_OUTPUT_PIXELS, progress=None, tiles_across=None, overlay=0.0,
               fill_order="rows", seed=0, small_tile_areas=(), target_faces=None,
               output_size=None, cut_off=(0, 0), photo=None, save=True):
    """
    tile_width, tile_height: size of one cell in the target.
    output_tile_size: (width, height) each cell is drawn at. Default: the cell size.
        The renderer must have been built for the same size.
    progress: optional function called as progress(cells_done, cells_total).
    tiles_across: scale the target so the mosaic is this many tiles wide.
    overlay: 0 to 0.3, how much of the target to blend over the finished mosaic.
    fill_order: "rows", or "random" to choose tiles in an order shuffled with `seed`.
    small_tile_areas: boxes around faces that need 2 x 2 smaller tiles in place of each one, as
        parts of the target. See split_cells() in grid.py.
    target_faces: boxes around all faces. Large photos keep away from them.
    output_size: exact (width, height) of the finished picture, for a print. A tile is then not always a
        whole number of pixels wide, so some are drawn one pixel smaller than others.
    cut_off: the part of the width and of the height that is cut off at each edge after printing.
    photo: the target, if it is already opened (and perhaps cropped). Then target_path is not read.
    save: False = only return the picture. A print is saved with its size in mm by printing/export.py.
    """
    if output_size is None:
        output_size = plan_output_size(
            target_path, tile_width, tile_height, enlargement, output_tile_size, max_output_pixels, tiles_across)
    out_width, out_height = output_size

    photo = photo or open_photo(target_path)
    target = photo
    target_size = grid.gridded_size(photo.width, photo.height, tile_width, tile_height, enlargement, tiles_across)
    if target_size != photo.size:
        target = photo.resize(target_size, Image.LANCZOS)

    grid_width, grid_height = grid.grid_dimensions(target.width, target.height, tile_width, tile_height)
    output_tile_size = out_width / grid_width, out_height / grid_height
    print(f"[pipeline] target {target.width}x{target.height} -> grid {grid_width}x{grid_height}"
          f" -> output {out_width}x{out_height} ({out_width * out_height / 1e6:.1f} megapixels)")

    output = Image.new("RGB", (out_width, out_height))
    cells = list(grid.iter_cells(target.width, target.height, tile_width, tile_height))
    if small_tile_areas:
        whole = len(cells)
        cells = grid.split_cells(cells, small_tile_areas, target.width, target.height)
        print(f"[pipeline] {(len(cells) - whole) // 3} of the {whole} cells get 2 x 2 smaller tiles")
    layout = grid_width, grid_height, target_faces, tile_width / target.width, tile_height / target.height
    on_face = cells_on_faces(*layout)
    for cell in cells:
        if cell.part is not None:
            on_face[cell.gy, cell.gx] = True
    # Nothing that must be seen goes in the cells that are cut off after printing.
    margin_x, margin_y = math.ceil(cut_off[0] * grid_width), math.ceil(cut_off[1] * grid_height)
    on_face[:margin_y] = on_face[grid_height - margin_y:] = True
    on_face[:, :margin_x] = on_face[:, grid_width - margin_x:] = True
    no_large_photos = on_face | cells_near_heads(*layout, target.width / target.height)
    covered_cells = renderer.plan_layout(
        grid.cell_colors(target, tile_width, tile_height), on_face, no_large_photos, max(margin_x, margin_y))
    cells = [cell for cell in cells if (cell.gx, cell.gy) not in covered_cells]

    if fill_order == "random":
        cells = [cells[i] for i in np.random.default_rng(seed).permutation(len(cells))]
    elif fill_order != "rows":
        raise ValueError(f"Unknown fill order: {fill_order!r} (expected 'rows' or 'random')")
    progress = progress or print_progress

    # Written with ( ) instead of [ ]: cells are cropped only when asked for,
    # so this costs nothing for renderers that ignore it.
    renderer.prepare(grid.crop_cell(target, cell) for cell in cells)

    if hasattr(renderer, "render_batch"):
        _run_batched(target, output, renderer, cells, batch_size, output_tile_size, progress)
    else:
        _run_per_cell(target, output, renderer, cells, output_tile_size, progress)

    changed = set(renderer.add_unused_photos())
    for cell in cells:
        if cell.position in changed:
            paste_tile(output, renderer.draw_again(grid.crop_cell(target, cell), cell.position), cell, output_tile_size)

    # Cells left over at the right and bottom edges are not in the mosaic, so
    # the overlay must leave out the same part of the photo.
    scale_x, scale_y = photo.width / target.width, photo.height / target.height
    covered = (0, 0, grid_width * tile_width * scale_x, grid_height * tile_height * scale_y)
    add_overlay(output, photo, overlay, covered)
    renderer.draw_large_photos(output)  # after the overlay, so they stay as they are

    if save:
        output.save(output_path)
        print(f"[pipeline] saved -> {output_path}")
    return output


def print_progress(done, total):
    print(f"  {done}/{total} cells ({100 * done / total:.0f}%)")


def paste_tile(output, patch, cell, output_tile_size):
    """
    Put a drawn tile in its place. Quarters of a cell get it at half the size.
    output_tile_size need not be whole numbers: each edge then goes to the nearest pixel.
    """
    left, top = round(cell.gx * output_tile_size[0]), round(cell.gy * output_tile_size[1])
    width = round((cell.gx + 1) * output_tile_size[0]) - left
    height = round((cell.gy + 1) * output_tile_size[1]) - top
    if cell.part is not None:  # a quarter of a cell
        small_width, small_height = (width + 1) // 2, (height + 1) // 2  # an odd size: one pixel overlaps
        patch = patch.resize((small_width, small_height), Image.LANCZOS)
        left += (cell.part % 2) * (width - small_width)
        top += (cell.part // 2) * (height - small_height)
    elif patch.size != (width, height):  # a pixel too large
        patch = patch.crop((0, 0, width, height))
    output.paste(patch, (left, top))


def _run_per_cell(target, output, renderer, cells, output_tile_size, progress):
    for i, cell in enumerate(cells):
        region = grid.crop_cell(target, cell)
        patch = renderer.render(region, cell.position)
        paste_tile(output, patch, cell, output_tile_size)

        if (i + 1) % 1000 == 0 or i + 1 == len(cells):
            progress(i + 1, len(cells))


def _run_batched(target, output, renderer, cells, batch_size, output_tile_size, progress):
    for i in range(0, len(cells), batch_size):
        batch_cells = cells[i:i + batch_size]
        regions = [grid.crop_cell(target, cell) for cell in batch_cells]
        positions = [cell.position for cell in batch_cells]
        patches = renderer.render_batch(regions, positions)

        for cell, patch in zip(batch_cells, patches):
            paste_tile(output, patch, cell, output_tile_size)

        progress(i + len(batch_cells), len(cells))
