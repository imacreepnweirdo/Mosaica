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
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_config
from mosaica.faces.detector import Face
from mosaica.faces.grid_plan import cells_on_faces
from mosaica.rendering import large_photos
from mosaica.rendering.large_photos import EDGE, GAP, LEFT_OUT, LINE, SIZE, choose_places
from mosaica.tests.test_batching import FakeEmbeddingExtractor
from mosaica.tests.test_crops import colorful_photo, save_photos

TILE = 8


def test_best_places():
    """The dynamic programming finds the same lowest cost as trying every combination."""
    rng = np.random.default_rng(0)
    edges = [0, 7, 14]
    for attempt in range(20):
        costs = rng.uniform(0, 50, (3, 14, 9))
        costs[rng.random(costs.shape) < 0.5] = np.inf
        if attempt % 2:
            costs[1] = np.inf  # a photo without any place
        # The best row in each line, and then every combination of places
        at = np.concatenate([costs[:, 0:2].min(axis=1), costs[:, 7:9].min(axis=1)], axis=1)
        lowest = np.inf
        for places in itertools.product([None, *range(18)], repeat=3):
            used = [place for place in places if place is not None]
            if all(b // 9 > a // 9 or (b // 9 == a // 9 and b - a >= SIZE + GAP) for a, b in zip(used, used[1:])):
                lowest = min(lowest, sum(LEFT_OUT if p is None else at[i, p] for i, p in enumerate(places)))
        cost, chosen = large_photos._place_on_lines(costs, edges)
        assert np.isclose(cost, lowest), (attempt, cost, lowest)
        again = sum(LEFT_OUT if place is None else costs[i, place[1], place[0]] for i, place in enumerate(chosen))
        assert np.isclose(again, cost), "the places must belong to the cost"
    print("test_best_places: OK")


def test_rules():
    """Reading order, gaps, edges and blocked cells, for few and for too many photos."""
    rng = np.random.default_rng(1)
    colors = rng.uniform(0, 100, (40, 60, 3))
    blocked = np.zeros((40, 60), dtype=bool)
    blocked[8:25, 20:38] = True
    for count in (0, 1, 12, 80):
        pictures = [colorful_photo(seed, (30, 30)) for seed in range(count)]
        found = choose_places(pictures, colors, blocked)
        assert len(found) == count
        places = [place for place in found if place]
        assert len(places) == count or count == 80 and 20 < len(places) < 80, (count, len(places))
        for column, row in places:
            assert EDGE <= column <= 60 - EDGE - SIZE and EDGE <= row <= 40 - EDGE - SIZE
            assert not blocked[row:row + SIZE, column:column + SIZE].any()
        for (x1, y1), (x2, y2) in itertools.combinations(places, 2):
            assert max(abs(x1 - x2), abs(y1 - y2)) >= SIZE + GAP
        for (x1, y1), (x2, y2) in zip(places, places[1:]):
            same_line = x2 >= x1 + SIZE + GAP and abs(y2 - y1) <= LINE - SIZE - GAP
            assert same_line or y2 >= y1 + SIZE + GAP, "not in reading order"
    assert choose_places(pictures[:2], colors[:6], blocked[:6]) == [None, None], "no room at all"
    print("test_rules: OK")


def test_cells_on_faces():
    face = Face(0.42, 0.42, 0.58, 0.58)
    on_face = cells_on_faces(10, 10, [face], 0.1, 0.1)
    assert on_face[4:6, 4:6].all() and not on_face[0].any() and not on_face[:, 0].any()
    assert not cells_on_faces(10, 10, None, 0.1, 0.1).any()
    print("test_cells_on_faces: OK")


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
                                  photo_list=photo_list, target_faces=(face,), **options)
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
    test_cells_on_faces()
    test_centered_on_faces()
    with tempfile.TemporaryDirectory() as folder:
        made = test_whole_mosaics(folder)
        test_command_line(folder, *made)
    print("\nAll large photo tests passed.")
