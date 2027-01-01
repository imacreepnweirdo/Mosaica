"""
Check that several crops per photo work, and still count as one photo.

    python -m mosaica.tests.test_crops
"""

import os
import tempfile

import numpy as np
from PIL import Image

from mosaica.analysis.metrics import repeat_scores
from mosaica.codebook.crops import make_crops
from mosaica.codebook.loader import load_codebook
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_mosaic
from mosaica.matching.strategies import build_avoidance


def colorful_photo(seed, size=(480, 320)):
    """Big random color blocks, so every crop looks different."""
    blocks = np.random.default_rng(seed).integers(0, 256, (4, 6, 3), dtype=np.uint8)
    return Image.fromarray(blocks).resize(size, Image.NEAREST)


def save_photos(folder, count):
    os.makedirs(folder)
    for i in range(count):
        size = (480, 320) if i % 2 else (320, 480)
        colorful_photo(i, size).save(os.path.join(folder, f"{i:02}.png"))
    return folder


def test_make_crops():
    photo = colorful_photo(0)
    for count in (1, 3, 7):
        crops = make_crops(photo, count)
        assert len(crops) == count
        assert crops[0].size == photo.size
        assert all(crop.size == (192, 192) for crop in crops[1:])  # 60% of 320

    assert len(make_crops(Image.new("RGB", (480, 320), "blue"), 7)) == 1, "a plain photo has only one useful crop"
    assert len(make_crops(photo, 7, min_side=200)) == 1, "too small to cut up"
    print("test_make_crops: OK")


def test_codebook_remembers_photos(folder):
    photos = save_photos(os.path.join(folder, "photos"), 5)
    Image.new("RGB", (480, 320), "blue").save(os.path.join(photos, "plain.png"))

    for run in ("new", "cached"):
        small = load_codebook(photos, 16, 16, os.path.join(folder, "cache"), crops=7)
        assert small.photo_of == [0] * 7 + [1] * 7 + [2] * 7 + [3] * 7 + [4] * 7 + [5], run
        assert small.photos[5] == "plain.png"
    # Bigger tiles of another shape must be the same crops in the same order.
    big = load_codebook(photos, 48, 64, use_cache=False, crops=7)
    assert big.photo_of == small.photo_of
    # Asking for fewer crops must not return the cached 7.
    assert len(load_codebook(photos, 16, 16, os.path.join(folder, "cache"), crops=1)) == 6
    print("test_codebook_remembers_photos: OK")


def test_enough_candidates():
    """Ban as many photos as possible: there must still be an allowed tile to choose."""
    photo_of = [tile // 7 for tile in range(30 * 7)]
    for options in ({"avoid_radius": 2}, {"avoid_radius": 2, "any_order": True}, {"avoid_repeat_within": 6}):
        avoidance, lookahead_k = build_avoidance(**options, photo_of=photo_of)
        assert lookahead_k > avoidance.max_banned * 7
        # Every cell wants the same tiles in the same order, the hardest case.
        ranked = list(range(lookahead_k))
        positions = [(x, y) for y in range(8) for x in range(12)]
        if "any_order" in options:
            np.random.default_rng(0).shuffle(positions)
            positions = [tuple(position) for position in positions]
        grid = np.zeros((8, 12), dtype=int)
        for x, y in positions:
            grid[y, x] = photo_of[avoidance.choose(ranked, position=(x, y))]
        if "avoid_radius" in options:
            assert repeat_scores(grid)["repeat_near"] == 0
        else:
            assert all(len(set(grid.ravel()[i:i + 7])) == 7 for i in range(grid.size - 6))
    print("test_enough_candidates: OK")


def test_repeats_and_counts_use_photos(folder):
    """A whole mosaic with 30 photos and 7 crops: no photo near itself, whatever the batch size."""
    photos = save_photos(os.path.join(folder, "photos"), 30)
    target = os.path.join(folder, "target.png")
    Image.linear_gradient("L").resize((320, 240)).convert("RGB").save(target)
    grids = {}
    for fill_order in ("rows", "random"):
        config = MosaicConfig(mode="photo", target_path=target, output_path=os.path.join(folder, "out.png"),
                              codebook_dir=photos, crops=7, cache_dir=os.path.join(folder, "cache"),
                              fill_order=fill_order)
        for batch_size in (1, 7, 128):
            renderer = build_renderer(config)
            run_mosaic(target, config.output_path, renderer, 16, 16, batch_size=batch_size,
                       progress=lambda *_: None, fill_order=fill_order)
            grids[fill_order, batch_size] = renderer.tile_grid()
        for batch_size in (1, 7):
            assert np.array_equal(grids[fill_order, batch_size], grids[fill_order, 128]), (fill_order, batch_size)
        assert len(np.unique(renderer.tile_grid())) > 30, "the closer crops should be used too"
        assert repeat_scores(renderer.photo_grid())["repeat_near"] == 0, fill_order

        counts = dict(renderer.photo_counts())
        assert len(counts) == 30 and sum(counts.values()) == 20 * 15
    assert not np.array_equal(grids["rows", 128], grids["random", 128])
    print("test_repeats_and_counts_use_photos: OK")


if __name__ == "__main__":
    test_make_crops()
    test_enough_candidates()
    for test in (test_codebook_remembers_photos, test_repeats_and_counts_use_photos):
        with tempfile.TemporaryDirectory() as folder:
            test(folder)
    print("\nAll crop tests passed.")
