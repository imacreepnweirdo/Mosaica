"""
Check the large starred photos: where they go, how they are drawn, and that the
small tiles around them stay correct.

    python -m mosaica.tests.test_large_photos
"""

import contextlib
import io
import itertools
import json
import os
import tempfile

import numpy as np
from PIL import Image

from mosaica import cli
from mosaica.codebook.crops import cut_centered
from mosaica.core.color import rgb_to_lab
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_config
from mosaica.faces.detector import Face, head
from mosaica.faces.grid_plan import cells_near_heads, cells_on_faces, hair
from mosaica.rendering.large_photos import (
    GAP, LEFT_OUT, TOO_CLOSE, _places_in_order, choose_places, choose_size_and_places, size_in_cells)
from mosaica.tests.test_batching import FakeEmbeddingExtractor
from mosaica.tests.test_crops import colorful_photo, save_photos

TILE = 8
SIZE = 4  # 10% of 40 tiles across


def test_best_places():
    """The dynamic programming finds the same lowest cost as trying every combination."""
    rng = np.random.default_rng(0)

    def total_cost(places, cost_at, row_at):
        total, before = 0, None
        for photo, place in enumerate(places):
            if place is None:
                total += LEFT_OUT
                continue
            total += cost_at[photo, place]
            here = (place % 9, row_at[photo, place])
            if before:
                total += TOO_CLOSE * max(0, 1 - np.hypot(here[0] - before[0], here[1] - before[1]) / 10) ** 2
            before = here
        return total

    for attempt in range(20):
        cost_at = rng.uniform(0, 50, (3, 18))  # 2 lines with 9 columns
        cost_at[rng.random(cost_at.shape) < 0.5] = np.inf
        if attempt % 2:
            cost_at[attempt // 2 % 3] = np.inf  # a photo without any place
        row_at = rng.integers(0, 2, cost_at.shape) + np.repeat([0, 7], 9)
        lowest = np.inf
        for places in itertools.product([None, *range(18)], repeat=3):
            used = [place for place in places if place is not None]
            if all(b // 9 > a // 9 or (b // 9 == a // 9 and b - a >= 6) for a, b in zip(used, used[1:])):
                lowest = min(lowest, total_cost(places, cost_at, row_at))
        cost, chosen = _places_in_order(cost_at, row_at, columns=9, step=6, even_distance=10)
        assert np.isclose(cost, lowest), (attempt, cost, lowest)
        assert np.isclose(total_cost(chosen, cost_at, row_at), cost), "the places must belong to the cost"
    print("test_best_places: OK")


def test_rules():
    """Reading order, gaps, edges and blocked cells, for few and for too many photos."""
    rng = np.random.default_rng(1)
    colors = rng.uniform(0, 100, (40, 60, 3))
    blocked = np.zeros((40, 60), dtype=bool)
    blocked[8:25, 20:38] = True
    for count, size, edge in ((0, 3, 2), (1, 5, 2), (12, 5, 4), (80, 3, 2)):
        pictures = [colorful_photo(seed, (30, 30)) for seed in range(count)]
        found = choose_places(pictures, colors, blocked, size, edge)
        assert len(found) == count
        places = [place for place in found if place]
        assert len(places) == count or count == 80 and 20 < len(places) < 80, (count, len(places))
        for column, row in places:
            assert edge <= column <= 60 - edge - size and edge <= row <= 40 - edge - size
            assert not blocked[row:row + size, column:column + size].any()
        for (x1, y1), (x2, y2) in itertools.combinations(places, 2):
            assert max(abs(x1 - x2), abs(y1 - y2)) >= size + GAP
        for (x1, y1), (x2, y2) in zip(places, places[1:]):
            same_line = x2 >= x1 + size + GAP and abs(y2 - y1) <= size
            assert same_line or y2 >= y1 + size + GAP, "not in reading order"
    assert choose_places(pictures[:2], colors[:6], blocked[:6]) == [None, None], "no room at all"
    print("test_rules: OK")


def test_spread():
    """All photos fit better in one corner, by 20 Lab. They still go everywhere, in order."""
    colors = np.zeros((60, 90, 3))
    colors[:, :, 0] = 50
    colors[40:, 50:, 0] = 30
    pictures = [Image.new("RGB", (30, 30), (70, 70, 70))] * 9
    places = np.array(choose_places(pictures, colors, np.zeros((60, 90), dtype=bool), 5))
    in_part = np.histogram2d(places[:, 1], places[:, 0], bins=2, range=[[0, 60], [0, 90]])[0]
    assert in_part.min() >= 1 and in_part.max() <= 4, in_part
    print("test_spread: OK")


def test_smaller_before_dropping():
    colors = np.zeros((30, 40, 3))
    free = np.zeros((30, 40), dtype=bool)
    picture = Image.new("RGB", (30, 30))
    assert size_in_cells(5, 120) == 6 and size_in_cells(5, 100) == 5 and size_in_cells(5, 30) == 3
    assert choose_size_and_places([picture] * 4, colors, free, 6)[0] == 6
    size, places = choose_size_and_places([picture] * 20, colors, free, 6)
    assert 3 <= size < 6 and None not in places, (size, places)
    size, places = choose_size_and_places([picture] * 60, colors, free, 6)
    assert size == 3 and 20 <= 60 - places.count(None) < 60
    print("test_smaller_before_dropping: OK")


def test_cells_on_faces():
    face = Face(0.42, 0.42, 0.58, 0.58)
    on_face = cells_on_faces(10, 10, [face], 0.1, 0.1)
    assert on_face[4:6, 4:6].all() and not on_face[0].any() and not on_face[:, 0].any()
    assert not cells_on_faces(10, 10, None, 0.1, 0.1).any()
    print("test_cells_on_faces: OK")


def test_gap_around_heads():
    """A third of the face's width stays free around the head, the same distance across and down."""
    face = Face(0.4, 0.4, 0.52, 0.6)  # in a picture twice as wide as high; the gap is 0.04 of its width
    near = cells_near_heads(200, 100, [face], 1 / 200, 1 / 100, 2)
    rows, columns = np.nonzero(near)
    around = hair(face, 2)
    assert around.left < head(face).left and around.top < head(face).top and around.right > head(face).right
    assert abs(columns.min() / 200 - (around.left - 0.04)) <= 1 / 200
    assert abs((columns.max() + 1) / 200 - (around.right + 0.04)) <= 1 / 200
    assert abs(rows.min() / 100 - (around.top - 0.08)) <= 1 / 100, "0.04 of the width is 0.08 of the height"
    assert abs((rows.max() + 1) / 100 - (around.bottom + 0.08)) <= 1 / 100
    assert near[int(around.top * 100), int(around.left * 200)], "the corners of the head, where a bun can be"
    assert not near[rows.min(), columns.min()], "the gap is round at the corners"
    assert (near | ~cells_on_faces(200, 100, [face], 1 / 200, 1 / 100)).all(), "never less than the face itself"
    assert not cells_near_heads(200, 100, None, 1 / 200, 1 / 100, 2).any()

    # No photo in the gap, even if its color fits best there. In a narrow picture they become smaller first.
    picture = Image.new("RGB", (32, 32), "red")
    colors = np.zeros((40, 40, 3))
    face = Face(0.4, 0.4, 0.6, 0.65)
    near = cells_near_heads(40, 40, [face], 1 / 40, 1 / 40, 1)
    colors[near] = rgb_to_lab(np.array([[255.0, 0, 0]]))[0]
    size, places = choose_size_and_places([picture] * 8, colors, near, 8)
    assert size == 6 and None not in places
    for column, row in places:
        assert not near[row:row + size, column:column + size].any()
    everywhere = np.ones((40, 40), dtype=bool)
    assert choose_places([picture] * 2, colors, everywhere) == [None, None], "a close-up: no room at all"
    print("test_gap_around_heads: OK")


def test_centered_on_faces():
    """A wide photo is cut around the face, or as close to it as the photo's edge allows."""
    across = np.tile(np.arange(200, dtype=np.uint8), (100, 1))
    photo = Image.fromarray(across).convert("RGB")  # the color of a pixel is its x position

    def left(*faces):
        crop = cut_centered(photo, 1, [Face(*face) for face in faces])
        assert crop.size == (100, 100)
        return crop.getpixel((0, 50))[0]

    assert left() == 50
    assert left((0.6, 0.3, 0.7, 0.5)) == 80
    assert left((0.9, 0.3, 1.0, 0.5)) == 100
    assert abs(left((0.3, 0.3, 0.4, 0.5), (0.6, 0.3, 0.7, 0.5)) - 50) <= 1
    print("test_centered_on_faces: OK")


def test_whole_mosaics(folder):
    photos = os.path.join(folder, "photos")
    save_photos(photos, 30)
    names = sorted(os.listdir(photos))
    target = os.path.join(folder, "target.png")
    colorful_photo(99, (480, 320)).save(target)
    photo_list = os.path.join(folder, "list.json")
    with open(photo_list, "w") as f:
        json.dump([{"file": name, "starred": i in (3, 8, 12)} for i, name in enumerate(names)], f)
    face = Face(0.4, 0.3, 0.55, 0.6)

    for options in ({}, {"matcher": "hybrid"}, {"fill_order": "rows"}, {"small_tile_areas": (face,)}):
        made = {}
        for batch_size in (1, 13, 128):
            config = MosaicConfig("photo", target, os.path.join(folder, "out.png"), tile_width=TILE, tile_height=TILE,
                                  codebook_dir=photos, use_cache=False, use_faces=False, tiles_across=40,
                                  photo_list=photo_list, large_photo_percent=10, target_faces=(face,), **options)
            with contextlib.redirect_stdout(io.StringIO()):
                renderer = build_renderer(config, FakeEmbeddingExtractor())
                made[batch_size] = np.asarray(run_config(config, renderer, batch_size=batch_size))
        assert np.array_equal(made[1], made[13]) and np.array_equal(made[1], made[128]), options

        large = renderer.large_photos
        assert [photo.photo for photo in large] == [3, 8, 12]
        for photo in large:  # drawn exactly as they are, with the overlay on
            left, top = photo.column * TILE, photo.row * TILE
            drawn = made[1][top:top + SIZE * TILE, left:left + SIZE * TILE]
            assert np.array_equal(drawn, np.asarray(photo.picture)), options

        # No small tile of the same photo within 2 cells of a large one
        size = 2 if "small_tile_areas" in options else 1
        photo_grid = renderer.photo_grid()
        for photo in large:
            left, top = photo.column * size, photo.row * size
            around = photo_grid[top - 2 * size:top + (SIZE + 2) * size, left - 2 * size:left + (SIZE + 2) * size]
            assert (around == photo.photo).sum() == (SIZE * size) ** 2, options
        cells = sum(1 if len(p) == 2 else 0.25 for p in renderer.tile_at) + len(large) * SIZE ** 2
        assert cells == photo_grid.size / size ** 2, "every cell is covered exactly once"
        assert sum(count for _, count in renderer.photo_counts()) == len(renderer.tile_at) + len(large)
    print("test_whole_mosaics: OK")
    return photos, target, photo_list


def test_command_line(folder, photos, target, photo_list):
    out, preview = os.path.join(folder, "cli.png"), os.path.join(folder, "numbers.png")
    common = ["--mode", "photo", "--target", target, "--output", out, "--codebook-dir", photos, "--no-cache",
              "--no-faces", "--tiles-across", "40", "--tile-width", "8", "--tile-height", "8"]
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        cli.main([*common, "--photo-list", photo_list, "--numbered-preview", preview])
    for words in ("[order] photos ordered by list.json: 30 photos, 3 starred", "[large] 3: ",
                  "faces were not looked for"):
        assert words in printed.getvalue(), words
    yellow = (np.asarray(Image.open(preview)) == (255, 255, 0)).all(axis=2)
    assert yellow.any() and not (np.asarray(Image.open(out)) == (255, 255, 0)).all(axis=2).any()
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            cli.main([*common, "--numbered-preview", preview])
        except SystemExit:
            pass
        else:
            raise AssertionError("a numbered preview needs a photo list")
    print("test_command_line: OK")


if __name__ == "__main__":
    test_best_places()
    test_rules()
    test_spread()
    test_smaller_before_dropping()
    test_cells_on_faces()
    test_gap_around_heads()
    test_centered_on_faces()
    with tempfile.TemporaryDirectory() as folder:
        made = test_whole_mosaics(folder)
        test_command_line(folder, *made)
    print("\nAll large photo tests passed.")
