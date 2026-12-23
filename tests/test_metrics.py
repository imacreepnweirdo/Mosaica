"""
Check the quality metrics on cases where the right answer is known.

    python -m mosaica.tests.test_metrics
"""

import numpy as np

from mosaica.analysis.metrics import picture_scores, repeat_scores, tile_change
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


def test_tile_change():
    a = np.full((16, 16, 3), 100, dtype=np.uint8)
    assert tile_change(a, a)["tile_change"] == 0
    assert tile_change(a + 20, a)["tile_change"] > 5
    print("test_tile_change: OK")


if __name__ == "__main__":
    test_lab_reference_values()
    test_picture_scores()
    test_repeat_scores()
    test_tile_change()
    print("\nAll metric tests passed.")
