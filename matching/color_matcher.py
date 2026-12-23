"""
Mean-color matching: each image is summarized by its average color, and the
closest average wins. The average can be compared in RGB or in Lab (see
core/color.py for why Lab is closer to what people see).
"""

import numpy as np

from mosaica.core.color import rgb_to_lab
from mosaica.matching.base import FeatureExtractor, NearestNeighborMatcher


class ColorFeatureExtractor(FeatureExtractor):
    """Feature vector = the image's average color, as (R, G, B) or (L, a, b)."""

    def __init__(self, color_space="rgb"):
        if color_space not in ("rgb", "lab"):
            raise ValueError(f"Unknown color space: {color_space!r} (expected 'rgb' or 'lab')")
        self.color_space = color_space

    def extract_batch(self, images):
        means = np.array([np.asarray(img).reshape(-1, 3).mean(axis=0) for img in images])
        return rgb_to_lab(means) if self.color_space == "lab" else means


def build_color_matcher(avoidance, lookahead_k, color_space="rgb"):
    """Convenience constructor: everything needed for color-based tile matching."""
    return NearestNeighborMatcher(ColorFeatureExtractor(color_space), avoidance, lookahead_k)
