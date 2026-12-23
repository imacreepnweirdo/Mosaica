"""
Check the options that change how a mosaic looks. Needs no CNN weights.

    python -m mosaica.tests.test_options
"""

import numpy as np
from PIL import Image

from mosaica.analysis.metrics import repeat_scores
from mosaica.matching.color_matcher import build_color_matcher
from mosaica.matching.strategies import NeighborhoodAvoidance, TilePicker, build_avoidance
from mosaica.rendering.photo_tile import PhotoTileRenderer, mean_color


def flat_tiles(count=30):
    rng = np.random.default_rng(0)
    return [Image.new("RGB", (8, 8), tuple(rng.integers(0, 256, 3).tolist())) for _ in range(count)]


def choose_grid(options, width=15, height=10):
    """Tiles chosen for a completely flat grey picture, the hardest case for repeats."""
    avoidance, lookahead_k = build_avoidance(**options)
    matcher = build_color_matcher(avoidance, lookahead_k)
    matcher.fit(flat_tiles())
    positions = [(x, y) for y in range(height) for x in range(width)]
    cells = [Image.new("RGB", (8, 8), (128, 128, 128))] * len(positions)
    return np.array(matcher.query_batch(cells, positions)).reshape(height, width)


def test_radius_stops_all_near_repeats():
    assert repeat_scores(choose_grid({"avoid_repeat_within": 6}))["repeat_near"] > 0
    assert repeat_scores(choose_grid({"avoid_radius": 2}))["repeat_near"] == 0
    assert repeat_scores(choose_grid({"avoid_radius": 2, "variety": 0.5}))["repeat_near"] == 0
    print("test_radius_stops_all_near_repeats: OK")


def test_radius_with_tiny_codebook():
    """With only 3 tiles, repeats cannot be avoided, but it must still work."""
    avoidance = NeighborhoodAvoidance(radius=2)
    chosen = [avoidance.choose([0, 1, 2], position=(x, 0)) for x in range(6)]
    assert chosen == [0, 1, 2, 0, 1, 2]
    print("test_radius_with_tiny_codebook: OK")


def test_variety():
    options = {"avoid_radius": 2, "variety": 0.5}
    first = choose_grid({**options, "seed": 1})
    assert np.array_equal(first, choose_grid({**options, "seed": 1})), "same seed must give the same picture"
    assert not np.array_equal(first, choose_grid({**options, "seed": 2}))

    # Tiles further than the limit must never be chosen.
    picker = TilePicker(variety=0.5)
    picks = {picker.pick([7, 8, 9], [10.0, 14.9, 15.1], (x, 0)) for x in range(50)}
    assert picks == {7, 8}
    print("test_variety: OK")


def test_color_shift():
    tile = Image.new("RGB", (8, 8), (100, 100, 100))
    cell = Image.new("RGB", (8, 8), (200, 100, 50))
    for shift, expected in [(0, (100, 100, 100)), (0.5, (150, 100, 75)), (1, (200, 100, 50))]:
        avoidance, lookahead_k = build_avoidance()
        matcher = build_color_matcher(avoidance, lookahead_k)
        matcher.fit([tile])
        drawn = PhotoTileRenderer(matcher, [tile], color_shift=shift).render(cell)
        assert np.allclose(mean_color(drawn), expected)
    print("test_color_shift: OK")


if __name__ == "__main__":
    test_radius_stops_all_near_repeats()
    test_radius_with_tiny_codebook()
    test_variety()
    test_color_shift()
    print("\nAll option tests passed.")
