"""
Check the optional soft order: early photos to the left, late ones to the right.

    python -m mosaica.tests.test_soft_order
"""

import contextlib
import io
import os
import tempfile

import numpy as np
from PIL import Image

from mosaica.analysis.metrics import repeat_scores
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_config
from mosaica.matching.color_matcher import build_color_matcher
from mosaica.matching.soft_order import SoftOrder
from mosaica.matching.strategies import build_avoidance
from mosaica.tests.test_batching import FakeEmbeddingExtractor
from mosaica.tests.test_crops import colorful_photo, save_photos


def test_ranking():
    """The ranking is exactly: distance, plus the penalty, for every tile."""
    rng = np.random.default_rng(0)
    tiles = [Image.new("RGB", (4, 4), tuple(rng.integers(0, 256, 3).tolist())) for _ in range(40)]
    matcher = build_color_matcher(build_avoidance()[0], lookahead_k=5)
    matcher.fit(tiles)
    cells = [Image.new("RGB", (4, 4), tuple(rng.integers(0, 256, 3).tolist())) for _ in range(9)]
    positions = [(column, 0) for column in range(9)]
    order = rng.permutation(40)

    plain = matcher.rank_batch(cells, positions)
    matcher.set_soft_order(SoftOrder(0.0, order, range(40)))
    assert matcher.rank_batch(cells, positions) == plain, "strength 0 changes nothing"

    soft_order = SoftOrder(0.7, order, range(40))
    soft_order.columns = 9
    matcher.set_soft_order(soft_order)
    for cell, (column, _), (found, _) in zip(cells, positions, matcher.rank_batch(cells, positions)):
        distances = np.linalg.norm(matcher.feature_extractor.extract_batch(tiles)
                                   - matcher.feature_extractor.extract_batch([cell]), axis=1)
        places = np.argsort(order) / 39
        worse = distances + 0.7 * distances.mean() * np.abs(places - column / 8)
        assert found == np.argsort(worse)[:5].tolist()
    print("test_ranking: OK")


def test_whole_mosaics(folder):
    photos = save_photos(os.path.join(folder, "photos"), 30)
    target = os.path.join(folder, "target.png")
    colorful_photo(99, (480, 320)).save(target)

    for matcher in ("color", "hybrid"):
        follows = []
        for strength in (0, 0.5, 1):
            made = []
            for batch_size in (1, 64):
                config = MosaicConfig("photo", target, os.path.join(folder, "out.png"), tile_width=8, tile_height=8,
                                      codebook_dir=photos, use_cache=False, use_faces=False, tiles_across=30,
                                      matcher=matcher, soft_order=strength)
                with contextlib.redirect_stdout(io.StringIO()):
                    renderer = build_renderer(config, FakeEmbeddingExtractor())
                    made.append(np.asarray(run_config(config, renderer, batch_size=batch_size)))
            assert np.array_equal(*made), "the batch size must not matter"
            grid = renderer.photo_grid()  # the order is by name, so it is the photo number
            assert repeat_scores(grid)["repeat_near"] == 0
            assert min(count for _, count in renderer.photo_counts()) >= 1
            columns = np.broadcast_to(np.arange(grid.shape[1]), grid.shape)
            follows.append(np.corrcoef(grid.ravel(), columns.ravel())[0, 1])
        assert follows[0] + 0.1 < follows[1] < follows[2], (matcher, follows)
    print("test_whole_mosaics: OK")


if __name__ == "__main__":
    test_ranking()
    with tempfile.TemporaryDirectory() as folder:
        test_whole_mosaics(folder)
    print("\nAll soft order tests passed.")
