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


def run_mosaic(target_path, output_path, renderer, tile_width, tile_height, enlargement=1, batch_size=DEFAULT_BATCH_SIZE):
    target = Image.open(target_path).convert("RGB")

    if enlargement != 1:
        target = target.resize(
            (target.width * enlargement, target.height * enlargement), Image.LANCZOS
        )

    out_width, out_height = grid.canvas_size(target.width, target.height, tile_width, tile_height)
    output = Image.new("RGB", (out_width, out_height))

    grid_width, grid_height = grid.grid_dimensions(target.width, target.height, tile_width, tile_height)
    print(f"[pipeline] target {target.width}x{target.height} -> grid {grid_width}x{grid_height}")

    cells = list(grid.iter_cells(target.width, target.height, tile_width, tile_height))

    if hasattr(renderer, "render_batch"):
        _run_batched(target, output, renderer, cells, batch_size, grid_height)
    else:
        _run_per_cell(target, output, renderer, cells, grid_height)

    output.save(output_path)
    print(f"[pipeline] saved -> {output_path}")
    return output


def _run_per_cell(target, output, renderer, cells, grid_height):
    for cell in cells:
        region = grid.crop_cell(target, cell)
        patch = renderer.render(region, (cell.gx, cell.gy))
        output.paste(patch, (cell.left, cell.top))

        if cell.gx == 0 and cell.gy % 10 == 0:
            print(f"  row {cell.gy}/{grid_height}")


def _run_batched(target, output, renderer, cells, batch_size, grid_height):
    for i in range(0, len(cells), batch_size):
        batch_cells = cells[i:i + batch_size]
        regions = [grid.crop_cell(target, cell) for cell in batch_cells]
        positions = [(cell.gx, cell.gy) for cell in batch_cells]
        patches = renderer.render_batch(regions, positions)

        for cell, patch in zip(batch_cells, patches):
            output.paste(patch, (cell.left, cell.top))

        done = i + len(batch_cells)
        print(f"  {done}/{len(cells)} cells ({100 * done / len(cells):.0f}%)")
