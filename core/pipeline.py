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

from PIL import Image
from mosaica.core import grid

DEFAULT_BATCH_SIZE = 128
DEFAULT_MAX_OUTPUT_PIXELS = 100_000_000  # 100 megapixels needs about 300 MB of memory


class OutputTooLargeError(ValueError):
    """The finished picture would have an unreasonable number of pixels."""


def plan_output_size(target_path, tile_width, tile_height, enlargement=1, output_tile_size=None,
                     max_output_pixels=DEFAULT_MAX_OUTPUT_PIXELS):
    """
    Work out the finished picture's (width, height) without making it.
    Raises OutputTooLargeError if that is more than max_output_pixels.
    """
    with Image.open(target_path) as target:  # reads only the file header, so this is fast
        columns, rows = grid.grid_dimensions(
            target.width * enlargement, target.height * enlargement, tile_width, tile_height)
    if columns == 0 or rows == 0:
        raise ValueError("the target is smaller than one cell; use a smaller cell size or --enlargement")

    out_tile_width, out_tile_height = output_tile_size or (tile_width, tile_height)
    width, height = columns * out_tile_width, rows * out_tile_height

    if width * height > max_output_pixels:
        raise OutputTooLargeError(
            f"the mosaic would be {width} x {height} = {width * height / 1e6:.0f} megapixels, over the limit of "
            f"{max_output_pixels / 1e6:.0f}. Use a smaller output tile, bigger cells, less enlargement, "
            f"or raise the limit.")
    return width, height


def run_mosaic(target_path, output_path, renderer, tile_width, tile_height, enlargement=1,
               batch_size=DEFAULT_BATCH_SIZE, output_tile_size=None,
               max_output_pixels=DEFAULT_MAX_OUTPUT_PIXELS, progress=None):
    """
    tile_width, tile_height: size of one cell in the target.
    output_tile_size: (width, height) each cell is drawn at. Default: the cell size.
        The renderer must have been built for the same size.
    progress: optional function called as progress(cells_done, cells_total).
    """
    out_width, out_height = plan_output_size(
        target_path, tile_width, tile_height, enlargement, output_tile_size, max_output_pixels)
    output_tile_size = output_tile_size or (tile_width, tile_height)

    target = Image.open(target_path).convert("RGB")
    if enlargement != 1:
        target = target.resize(
            (target.width * enlargement, target.height * enlargement), Image.LANCZOS
        )

    grid_width, grid_height = grid.grid_dimensions(target.width, target.height, tile_width, tile_height)
    print(f"[pipeline] target {target.width}x{target.height} -> grid {grid_width}x{grid_height}"
          f" -> output {out_width}x{out_height} ({out_width * out_height / 1e6:.1f} megapixels)")

    output = Image.new("RGB", (out_width, out_height))
    cells = list(grid.iter_cells(target.width, target.height, tile_width, tile_height))
    progress = progress or print_progress

    # Written with ( ) instead of [ ]: cells are cropped only when asked for,
    # so this costs nothing for renderers that ignore it.
    renderer.prepare(grid.crop_cell(target, cell) for cell in cells)

    if hasattr(renderer, "render_batch"):
        _run_batched(target, output, renderer, cells, batch_size, output_tile_size, progress)
    else:
        _run_per_cell(target, output, renderer, cells, output_tile_size, progress)

    output.save(output_path)
    print(f"[pipeline] saved -> {output_path}")
    return output


def print_progress(done, total):
    print(f"  {done}/{total} cells ({100 * done / total:.0f}%)")


def _paste(output, patch, cell, output_tile_size):
    out_tile_width, out_tile_height = output_tile_size
    output.paste(patch, (cell.gx * out_tile_width, cell.gy * out_tile_height))


def _run_per_cell(target, output, renderer, cells, output_tile_size, progress):
    for i, cell in enumerate(cells):
        region = grid.crop_cell(target, cell)
        patch = renderer.render(region, (cell.gx, cell.gy))
        _paste(output, patch, cell, output_tile_size)

        if (i + 1) % 1000 == 0 or i + 1 == len(cells):
            progress(i + 1, len(cells))


def _run_batched(target, output, renderer, cells, batch_size, output_tile_size, progress):
    for i in range(0, len(cells), batch_size):
        batch_cells = cells[i:i + batch_size]
        regions = [grid.crop_cell(target, cell) for cell in batch_cells]
        positions = [(cell.gx, cell.gy) for cell in batch_cells]
        patches = renderer.render_batch(regions, positions)

        for cell, patch in zip(batch_cells, patches):
            _paste(output, patch, cell, output_tile_size)

        progress(i + len(batch_cells), len(cells))
