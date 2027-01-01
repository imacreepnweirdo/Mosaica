"""
Check the quality metrics on cases where the right answer is known.

    python -m mosaica.tests.test_metrics
"""

import numpy as np

from mosaica.analysis.metrics import (face_structure, picture_scores, repeat_pattern, repeat_scores, tile_change,
                                       width_scores)
from mosaica.core.color import rgb_to_lab


def test_lab_reference_values():
    lab = rgb_to_lab([[255, 0, 0], [255, 255, 255], [0, 0, 0]])
    expected = [[53.24, 80.09, 67.20], [100, 0, 0], [0, 0, 0]]
    assert np.allclose(lab, expected, atol=0.05)
    print("test_lab_reference_values: OK")


def test_picture_scores():
    rng = np.random.default_rng(0)
    picture = np.kron(rng.integers(0, 256, (6, 6, 3)), np.ones((16, 16, 1))).astype(np.uint8)

    same = picture_scores(picture, picture, 16)
    assert same["color_near"] == 0 and same["color_far"] == 0 and same["structure"] > 0.999 and same["detail"] > 0.999

    brighter = np.clip(picture.astype(int) + 30, 0, 255)
    unrelated = rng.permutation(picture.reshape(-1, 3)).reshape(picture.shape)
    assert picture_scores(picture, brighter, 16)["color_near"] > 5
    assert picture_scores(picture, unrelated, 16)["structure"] < 0.5
    print("test_picture_scores: OK")


def test_repeat_scores():
    no_repeats = np.arange(20).reshape(4, 5)
    assert repeat_scores(no_repeats) == {"repeat_above": 0.0, "repeat_near": 0.0}

    one_tile = np.zeros((4, 5), dtype=int)
    assert repeat_scores(one_tile)["repeat_above"] == 100.0
    assert repeat_scores(one_tile)["repeat_near"] == 95.0  # only the first cell is new

    two_apart = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 0]])     # 0 repeats 2 rows down, 2 across
    three_apart = np.array([[0, 1], [2, 3], [4, 5], [0, 6]])    # 3 rows apart: allowed
    assert repeat_scores(two_apart)["repeat_near"] > 0
    assert repeat_scores(three_apart)["repeat_near"] == 0
    print("test_repeat_scores: OK")


def test_repeat_pattern():
    """Tiles that come back every 3 cells are a pattern, although none are near each other in a row."""
    stripes = np.array([[(x + 5 * y) % 3 + 3 * y for x in range(24)] for y in range(12)])
    assert repeat_pattern(stripes)["repeat_pattern"] == 100
    shuffled = np.random.default_rng(0).integers(0, 50, (60, 60))
    assert repeat_pattern(shuffled)["repeat_pattern"] < 5
    assert repeat_pattern(np.arange(20).reshape(4, 5))["repeat_pattern"] == 0
    print("test_repeat_pattern: OK")


def test_width_scores_ignore_the_grid():
    """The same picture at twice the size must get the same scores."""
    rng = np.random.default_rng(0)
    picture = np.kron(rng.integers(0, 256, (10, 10, 3)), np.ones((40, 40, 1)))
    noisy = np.clip(picture + np.kron(rng.normal(0, 40, (100, 100, 3)), np.ones((4, 4, 1))), 0, 255)
    bigger = np.ones((2, 2, 1))
    small, big = width_scores(picture, noisy), width_scores(np.kron(picture, bigger), np.kron(noisy, bigger))
    assert all(np.isclose(small[name], big[name], rtol=0.03) for name in small), (small, big)
    same = width_scores(picture, picture)
    assert same["wide_near"] == same["wide_far"] == 0 and same["wide_structure"] > 0.999
    print("test_width_scores_ignore_the_grid: OK")


def test_face_structure():
    """Only damage inside the face box counts."""
    picture = np.kron(np.random.default_rng(0).integers(0, 256, (20, 20, 3)), np.ones((10, 10, 1)))
    box = (0.25, 0.25, 0.75, 0.75)
    outside, inside = picture.copy(), picture.copy()
    outside[:40] = 128
    inside[80:120, 80:120] = 128
    assert face_structure(picture, outside, box) > 0.999
    assert face_structure(picture, inside, box) < 0.9
    print("test_face_structure: OK")


def test_tile_change():
    a = np.full((16, 16, 3), 100, dtype=np.uint8)
    assert tile_change(a, a)["tile_change"] == 0
    assert tile_change(a + 20, a)["tile_change"] > 5
    print("test_tile_change: OK")


if __name__ == "__main__":
    test_lab_reference_values()
    test_picture_scores()
    test_repeat_scores()
    test_repeat_pattern()
    test_width_scores_ignore_the_grid()
    test_face_structure()
    test_tile_change()
    print("\nAll metric tests passed.")
