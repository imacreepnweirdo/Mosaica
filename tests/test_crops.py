"""
Check that several crops per photo work, and still count as one photo.

    python -m mosaica.tests.test_crops
"""

import os
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaica import cli
from mosaica.analysis.metrics import repeat_scores
from mosaica.codebook import loader
from mosaica.codebook.crops import make_crops
from mosaica.codebook.loader import load_codebook
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_mosaic
from mosaica.faces import detector
from mosaica.faces.detector import Face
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


def where(crop):
    """Where a crop of a position photo was cut out (see below): left, top, right, bottom as parts of the photo."""
    pixels = np.asarray(crop) / 255
    return pixels[0, 0, 0], pixels[0, 0, 1], pixels[0, -1, 0], pixels[-1, 0, 1]


def test_crops_cut_no_face():
    """A face is completely in a crop or completely out of it, for wide, high and square tiles."""
    group = [Face(0.05 + i / 10, 0.4, 0.12 + i / 10, 0.52) for i in range(9)]
    for size, faces, fit in [
            ((900, 600), [Face(0.40, 0.3, 0.50, 0.5), Face(0.55, 0.2, 0.62, 0.35)], True),
            ((600, 900), [Face(0.10, 0.2, 0.40, 0.45), Face(0.60, 0.3, 0.75, 0.42)], True),
            ((900, 600), [Face(0.85, 0.0, 1.00, 0.25)], True),  # touches the corner of the photo
            ((900, 600), group, False),  # a row of people, too long for one tile
            ((600, 900), [Face(0.02, 0.05, 0.98, 0.98)], False)]:  # only a face
        # Red tells how far to the right a pixel is, green how far down.
        x, y = np.meshgrid(np.linspace(0, 255, size[0]), np.linspace(0, 255, size[1]))
        photo = Image.fromarray(np.dstack([x, y, 255 - x]).astype(np.uint8))

        for shape in (1.0, 2 / 3, 3 / 2):
            crops = make_crops(photo, 7, shape=shape, faces=faces)
            if len(faces) == 1 and not fit:
                assert len(crops) == 1, "every closer crop would cut the face"
                continue
            assert len(crops) == 7, (size, shape, len(crops))
            for number, crop in enumerate(crops):
                assert abs(crop.width / crop.height - shape) < 0.01
                left, top, right, bottom = where(crop)
                shown = 0
                for face in faces:
                    # 0.005: the colors only have 256 steps
                    inside = (left - 0.005 <= face.left and face.right <= right + 0.005
                              and top - 0.005 <= face.top and face.bottom <= bottom + 0.005)
                    outside = (face.right <= left + 0.005 or right - 0.005 <= face.left
                               or face.bottom <= top + 0.005 or bottom - 0.005 <= face.top)
                    assert inside or outside, (size, shape, number, face)
                    shown += inside
                if number == 0:
                    assert shown == len(faces) if fit else shown >= 3, (size, shape, shown)
    print("test_crops_cut_no_face: OK")


def test_faces_option(folder):
    """Crops keep clear of faces, --no-faces turns that off, and the cache keeps the two apart."""
    photos, target = save_photos(os.path.join(folder, "photos"), 20), os.path.join(folder, "target.png")
    Image.linear_gradient("L").resize((160, 160)).convert("RGB").save(target)

    def mosaic(*flags, faces=(), cache="cache"):
        with patch.object(detector, "find_faces", return_value=list(faces)), \
                patch.object(detector, "can_find_faces", return_value=True), \
                patch.object(loader, "can_find_faces", return_value=True):
            cli.main(["--mode", "photo", "--target", target, "--codebook-dir", photos, "--tiles-across", "10",
                      "--output", os.path.join(folder, "out.png"), "--cache-dir", os.path.join(folder, cache), *flags])
        return np.asarray(Image.open(os.path.join(folder, "out.png")))

    face = Face(0.1, 0.1, 0.35, 0.4)
    careful = mosaic(faces=[face])
    careless = mosaic("--no-faces", faces=[face])
    assert not np.array_equal(careful, careless)
    assert np.array_equal(mosaic(faces=[face]), careful), "from the cache"
    assert np.array_equal(mosaic(faces=[], cache="other"), careless), "no faces, nothing to keep clear of"
    print("test_faces_option: OK")


def test_codebook_remembers_photos(folder):
    photos = save_photos(os.path.join(folder, "photos"), 5)
    Image.new("RGB", (480, 320), "blue").save(os.path.join(photos, "plain.png"))

    for run in ("new", "cached"):
        small = load_codebook(photos, 16, 16, os.path.join(folder, "cache"), crops=7)
        assert small.photo_of == [0] * 7 + [1] * 7 + [2] * 7 + [3] * 7 + [4] * 7 + [5], run
        assert small.photos[5] == "plain.png"
    # Bigger tiles must be the same crops in the same order, even if rounding made their shape a bit different.
    small = load_codebook(photos, 9, 14, use_cache=False, crops=7)
    big = load_codebook(photos, 32, 50, use_cache=False, crops=7, shape=9 / 14)
    assert big.photo_of == small.photo_of
    for a, b in zip(small.tiles, big.tiles):
        assert np.abs(np.mean(a, axis=(0, 1)) - np.mean(b, axis=(0, 1))).max() < 5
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
    test_crops_cut_no_face()
    test_enough_candidates()
    for test in (test_codebook_remembers_photos, test_faces_option, test_repeats_and_counts_use_photos):
        with tempfile.TemporaryDirectory() as folder:
            test(folder)
    print("\nAll crop tests passed.")
