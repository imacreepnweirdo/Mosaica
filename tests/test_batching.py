"""
Batching must change speed, never the result: query_batch() has to pick
exactly the same tiles as calling query() once per cell.

Needs no CNN weights, so it runs in a few seconds:

    python -m mosaica.tests.test_batching          (from the folder containing mosaica/)
"""

import numpy as np
from PIL import Image

from mosaica.matching.base import FeatureExtractor
from mosaica.matching.color_matcher import build_color_matcher
from mosaica.matching.embedding_matcher import build_embedding_matcher
from mosaica.matching.hybrid_matcher import build_hybrid_matcher
from mosaica.matching.strategies import build_avoidance

BATCH_SIZES = [1, 7, 32, 128]
GRID_WIDTH = 20

# Every way of avoiding repeats has to survive batching.
AVOIDANCE_OPTIONS = {
    "cooldown": {"avoid_repeat_within": 6},
    "radius": {"avoid_radius": 2},
    "cooldown + variety": {"avoid_repeat_within": 6, "variety": 0.3, "seed": 1},
    "radius + variety": {"avoid_radius": 2, "variety": 0.3, "seed": 1},
}


class FakeEmbeddingExtractor(FeatureExtractor):
    """
    Stands in for the CNN: 8 numbers made by a fixed random projection of the
    pixels. It knows nothing about pictures, but it is fast and repeatable,
    and it ranks tiles differently from mean color, which is all we need.
    """

    def __init__(self):
        self.weights = np.random.default_rng(42).normal(size=(8 * 8 * 3, 8))

    def extract_batch(self, images):
        pixels = np.array([np.asarray(image, dtype=np.float64).ravel() for image in images])
        return pixels @ self.weights


def make_images():
    """30 random tiles, and 300 cells: a random mix of flat and noisy ones."""
    rng = np.random.default_rng(0)
    tiles = [Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)) for _ in range(15)]
    tiles += [Image.new("RGB", (8, 8), tuple(rng.integers(0, 256, 3).tolist())) for _ in range(15)]

    cells = []
    for _ in range(300):
        if rng.random() < 0.5:
            # similar flat colors, so many cells compete for the same tiles
            color = tuple((120 + rng.integers(-10, 10, 3)).tolist())
            cells.append(Image.new("RGB", (8, 8), color))
        else:
            cells.append(Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)))
    return tiles, cells


def make_matcher(kind, options):
    avoidance, lookahead_k = build_avoidance(**options)
    if kind == "color":
        return build_color_matcher(avoidance, lookahead_k, color_space="lab")
    if kind == "embedding":
        return build_embedding_matcher(avoidance, lookahead_k, FakeEmbeddingExtractor())
    return build_hybrid_matcher(avoidance, lookahead_k, variance_threshold=1000.0,
                                embedding_extractor=FakeEmbeddingExtractor())


def check_batching(kind):
    tiles, cells = make_images()
    positions = [(i % GRID_WIDTH, i // GRID_WIDTH) for i in range(len(cells))]

    for name, options in AVOIDANCE_OPTIONS.items():
        matcher = make_matcher(kind, options)
        matcher.fit(tiles)
        one_by_one = [matcher.query(cell, position) for cell, position in zip(cells, positions)]

        for batch_size in BATCH_SIZES:
            matcher = make_matcher(kind, options)
            matcher.fit(tiles)
            batched = []
            for i in range(0, len(cells), batch_size):
                batched.extend(matcher.query_batch(cells[i:i + batch_size], positions[i:i + batch_size]))

            different = sum(a != b for a, b in zip(one_by_one, batched))
            assert batched == one_by_one, (
                f"{kind}, {name}: batch size {batch_size} changed {different} of {len(cells)} tile choices")
    print(f"test_batching ({kind}): OK")


def test_color_batching():
    check_batching("color")


def test_embedding_batching():
    check_batching("embedding")


def test_hybrid_batching():
    check_batching("hybrid")

    # Make sure the test really mixes both routes; otherwise it proves little.
    tiles, cells = make_images()
    matcher = make_matcher("hybrid", AVOIDANCE_OPTIONS["cooldown"])
    matcher.fit(tiles)
    matcher.query_batch(cells)
    stats = matcher.stats()
    assert stats["color_matched"] > 50 and stats["embedding_matched"] > 50


if __name__ == "__main__":
    test_color_batching()
    test_embedding_batching()
    test_hybrid_batching()
    print("\nAll batching tests passed.")
