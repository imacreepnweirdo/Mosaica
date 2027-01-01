"""
Check the smaller tiles on small faces: cells that are cut into quarters.

    python -m mosaica.tests.test_small_tiles

The faces are made up, so neither the face model nor photos of people are needed.
"""

import contextlib
import io
import os
import tempfile

import numpy as np
from PIL import Image

from mosaica.core import grid
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.overlay import add_overlay
from mosaica.core.pipeline import run_config
from mosaica.faces.detector import Face
from mosaica.matching.strategies import NeighborhoodAvoidance, are_near
from mosaica.tests.test_batching import FakeEmbeddingExtractor
from mosaica.tests.test_crops import save_photos

FACES = (Face(0.1, 0.2, 0.4, 0.7), Face(0.35, 0.5, 0.6, 0.9))  # they overlap a little


def noise(width, height):
    return Image.fromarray(np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8))


def test_split_cells():
    """Cells in the ovals are replaced by four quarters, which together cover exactly the same pixels."""
    for cell_width, cell_height in [(16, 16), (9, 14)]:
        width, height = 20 * cell_width, 15 * cell_height
        image = noise(width, height)
        doubled = np.asarray(image).repeat(2, axis=0).repeat(2, axis=1)  # every pixel as 2 x 2 pixels
        whole = list(grid.iter_cells(width, height, cell_width, cell_height))
        cells = grid.split_cells(whole, FACES, width, height)

        quarters = {}
        for cell in cells:
            if cell.part is None:
                assert cell in whole
            else:
                quarters.setdefault((cell.gx, cell.gy), []).append(cell)
        assert len(cells) == len(whole) + 3 * len(quarters)
        assert (4, 6) in quarters and (9, 10) in quarters, "in the middle of the faces"
        assert (2, 3) not in quarters and (19, 14) not in quarters, "in the corner of a box, and far away"

        for (gx, gy), parts in quarters.items():
            assert [cell.position for cell in parts] == [(gx, gy, part) for part in range(4)]
            left, top = gx * cell_width, gy * cell_height
            for cell in parts:
                assert cell.left == left + (cell.part % 2) * cell_width / 2
                assert cell.top == top + (cell.part // 2) * cell_height / 2
                assert (cell.width, cell.height) == (cell_width / 2, cell_height / 2)
                # Matchers get it at the size of a whole cell: the same pixels, each one 2 x 2 times.
                left_2, top_2 = int(2 * cell.left), int(2 * cell.top)
                expected = doubled[top_2:top_2 + cell_height, left_2:left_2 + cell_width]
                assert np.array_equal(np.asarray(grid.crop_cell(image, cell)), expected)
    print("test_split_cells: OK")


def test_are_near():
    """Within 2 tiles; next to a small tile, small tiles are counted."""
    for a, b, near in [((0, 0), (2, 2), True), ((0, 0), (3, 0), False),
                       ((0, 0, 0), (0, 0, 3), True),  # two quarters of one cell
                       ((0, 0, 0), (1, 0, 0), True), ((0, 0, 0), (1, 0, 1), False),  # 2 and 3 quarters further
                       ((0, 0), (0, 1, 2), True), ((0, 0), (0, 2, 0), False),  # one and two quarters in between
                       ((5, 5), (4, 4, 0), True), ((5, 5), (3, 4, 1), False)]:
        assert are_near(a, b, 2) == are_near(b, a, 2) == near, (a, b)
    print("test_are_near: OK")


def test_enough_candidates():
    """max_banned must cover the worst case, whichever cells around a tile are cut into quarters."""
    for radius in (1, 2, 3, 4):
        for any_order in (True, False):
            most = NeighborhoodAvoidance(radius, any_order=any_order, small_tiles=True).max_banned
            for position in [(9, 9)] + [(9, 9, part) for part in range(4)]:
                # Quarters of this cell that are placed before this one
                near = 0 if len(position) == 2 else 3 if any_order else position[2]
                for x in range(9 - radius, 10 + radius):
                    for y in range(9 - radius, 10 + radius):
                        if (x, y) != (9, 9) and (any_order or (y, x) < (9, 9)):
                            near += max(are_near(position, (x, y), radius),
                                        sum(are_near(position, (x, y, part), radius) for part in range(4)))
                assert near <= most, (radius, any_order, position, near, most)
    print("test_enough_candidates: OK")


def test_drawing(folder):
    """
    Every small tile is in the right place, also if tiles have an odd size.
    Color mode draws the average color of each cell, so the result is known.
    """
    target = os.path.join(folder, "target.png")
    noise(320, 240).resize((320, 240)).save(target)
    image = Image.open(target)
    for tile_width in (16, 15):
        config = MosaicConfig("color", target, os.path.join(folder, "out.png"), tiles_across=None, overlay=0,
                              output_tile_width=tile_width, small_tile_areas=FACES)
        made = np.asarray(run_config(config, build_renderer(config))).astype(int)
        small = (tile_width + 1) // 2
        cells = grid.split_cells(list(grid.iter_cells(320, 240, 16, 16)), FACES, 320, 240)
        assert any(cell.part == 3 for cell in cells)
        for cell in cells:
            color = np.asarray(grid.crop_cell(image, cell)).mean(axis=(0, 1))
            left, top = cell.gx * tile_width, cell.gy * tile_width
            drawn = made[top:top + tile_width, left:left + tile_width]
            if cell.part is not None:
                # Of an odd size, two quarters share the middle row or column; leave that out.
                across = slice(0, tile_width - small) if cell.part % 2 == 0 else slice(small, None)
                down = slice(0, tile_width - small) if cell.part < 2 else slice(small, None)
                drawn = drawn[down, across]
            assert np.abs(drawn - color).max() <= 1, (tile_width, cell)
        assert made.min() > 50, "no black gaps"
    print("test_drawing: OK")


def test_whole_mosaics(folder):
    """Batch size, repeats, counts and overlay with 60 photos, for two matchers and both fill orders."""
    photos, target = save_photos(os.path.join(folder, "photos"), 60), os.path.join(folder, "target.png")
    Image.linear_gradient("L").resize((160, 120)).convert("RGB").save(target)

    for matcher, fill_order in (("color", "random"), ("hybrid", "random"), ("color", "rows")):
        made, tiles = {}, {}
        for batch_size, overlay in ((1, 0), (7, 0), (128, 0), (32, 0.2)):
            config = MosaicConfig("photo", target, os.path.join(folder, "out.png"), tile_width=8, tile_height=8,
                                  output_tile_width=11, tiles_across=20, overlay=overlay, codebook_dir=photos,
                                  crops=2, use_faces=False, matcher=matcher, fill_order=fill_order,
                                  cache_dir=os.path.join(folder, "cache"), small_tile_areas=FACES)
            renderer = build_renderer(config, FakeEmbeddingExtractor())
            made[batch_size] = run_config(config, renderer, batch_size=batch_size, progress=lambda *_: None)
            tiles[batch_size] = renderer.tile_at
        for batch_size in (1, 7):
            assert tiles[batch_size] == tiles[128] and made[batch_size] == made[128], (matcher, fill_order, batch_size)

        photo_at = {position: renderer.photo_of[tile] for position, tile in renderer.tile_at.items()}
        positions = sorted(photo_at)
        for i, a in enumerate(positions):
            for b in positions[i + 1:]:
                assert photo_at[a] != photo_at[b] or not are_near(a, b, 2), (matcher, fill_order, a, b)

        small = sum(len(position) == 3 for position in positions)
        assert small > 100 and len(positions) == 20 * 15 - small // 4 + small
        assert sum(count for _, count in renderer.photo_counts()) == len(positions)
        photo_grid = renderer.photo_grid()  # one number for every quarter of a cell
        assert photo_grid.shape == (30, 40)
        assert photo_grid[2 * 7 + 1, 2 * 5] == photo_at[5, 7, 2] and photo_grid[1, 1] == photo_at[0, 0]

        # The overlay is the same as on a mosaic without small tiles: the photo is blended over the whole picture.
        add_overlay(made[128], Image.open(target), 0.2)
        assert made[128] == made[32], (matcher, fill_order)
    print("test_whole_mosaics: OK")


if __name__ == "__main__":
    test_split_cells()
    test_are_near()
    test_enough_candidates()
    for test in (test_drawing, test_whole_mosaics):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as printed:
            test(folder)
        print(printed.getvalue().splitlines()[-1])  # without the progress messages
    print("\nAll small tile tests passed.")
