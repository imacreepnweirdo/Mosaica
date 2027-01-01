"""
Hybrid matching: route each cell to color-matching or embedding-matching
based on how "flat" or "textured" that specific region of the target is.

Why this exists: the color-vs-embedding comparison on a real photo showed
embedding matching can actively hurt flat, low-detail regions (water, sky)
by choosing texturally "interesting" tiles that don't tile cleanly next to
each other, while helping textured regions (bark, foliage) where matching
on texture is exactly the point. Instead of picking one matcher for the
whole image, decide per cell, based on the cell itself.

"Internal variance" of a region = pixel variance within that cropped patch
of the target. Low variance = flat/uniform (route to color matching, which
is naturally biased toward smooth-looking results). High variance =
textured/detailed (route to embedding matching, which can actually tell
different textures apart).
"""

import numpy as np

from mosaica.matching.base import choose_in_order

# The one place these defaults live; config.py and cli.py import them from here.
DEFAULT_VARIANCE_PERCENTILE = 95.0
DEFAULT_VARIANCE_FLOOR = 300.0


def region_variance(region_image):
    """
    A single number summarizing how visually 'busy' a region is: the mean
    per-channel pixel variance across the region. Flat regions (sky, calm
    water) score low; edges/texture (bark, foliage, hair) score high.
    """
    arr = np.array(region_image.convert("RGB"), dtype=np.float64)
    pixels = arr.reshape(-1, 3)
    return float(pixels.var(axis=0).mean())


class HybridMatcher:
    """
    Wraps a color-based matcher and an embedding-based matcher, both fit on
    the SAME codebook, and routes each query to whichever is appropriate
    based on the query region's internal variance.
    """

    def __init__(self, color_matcher, embedding_matcher, variance_threshold=None,
                 variance_percentile=DEFAULT_VARIANCE_PERCENTILE, variance_floor=DEFAULT_VARIANCE_FLOOR):
        """
        variance_threshold: cells at or above this variance use the embedding
            matcher. None = work it out for each picture in prepare().
        variance_percentile: used when the threshold is None. 95 means "the
            busiest 5% of this picture's cells use the embedding matcher".
        variance_floor: the automatic threshold never goes below this. Without
            it, part of a completely flat picture would still count as busy.
        """
        if color_matcher.avoidance is not embedding_matcher.avoidance:
            raise ValueError("both matchers must share one AvoidanceStrategy")

        self.color_matcher = color_matcher
        self.embedding_matcher = embedding_matcher
        self.variance_threshold = variance_threshold
        self.variance_percentile = variance_percentile
        self.variance_floor = variance_floor

        self._variances = []
        self._color_count = 0
        self._embedding_count = 0

    @property
    def avoidance(self):
        return self.color_matcher.avoidance

    def set_soft_order(self, soft_order):
        self.color_matcher.set_soft_order(soft_order)
        self.embedding_matcher.set_soft_order(soft_order)

    def fit(self, tiles, cache_dir=None, cache_key=None):
        # Color matching is cheap -- no caching needed.
        self.color_matcher.fit(tiles)
        # Embedding matching is expensive -- cache codebook features.
        self.embedding_matcher.fit(tiles, cache_dir=cache_dir, cache_key=cache_key)

    def prepare(self, region_images):
        """
        Look at every cell of the picture before any tile is chosen, and set
        the threshold from them. Does nothing if a threshold was given.
        """
        if self.variance_threshold is None:
            variances = [region_variance(image) for image in region_images]
            self.variance_threshold = max(self.variance_floor,
                                          float(np.percentile(variances, self.variance_percentile)))

    def query(self, region_image, position=None):
        """region_image: a PIL Image cropped from the target -> best tile index."""
        return self.query_batch([region_image], [position])[0]

    def query_batch(self, region_images, positions=None):
        """
        Same result as calling query() once per image, for any batch size.

        Works in two steps:
          1. Rank the candidate tiles. This has no memory: a cell's ranking
             never depends on other cells. So all flat cells can be ranked
             together, and all textured cells together (one big CNN call).
          2. Choose one tile per cell. This DOES have memory: the cooldown
             remembers recent picks. So it runs one cell at a time, in the
             original cell order, whichever route each cell took.

        An earlier version did both steps for the color cells and only then
        for the textured cells. The cooldown then saw the picks in the wrong
        order, so results changed with the batch size and tiles could repeat
        right next to each other.
        """
        if not region_images:
            return []
        if self.variance_threshold is None:
            raise RuntimeError("Give a variance_threshold, or call prepare() with all cells first")

        variances = [region_variance(img) for img in region_images]
        self._variances.extend(variances)

        color_cells = [i for i, v in enumerate(variances) if v < self.variance_threshold]
        embedding_cells = [i for i, v in enumerate(variances) if v >= self.variance_threshold]
        self._color_count += len(color_cells)
        self._embedding_count += len(embedding_cells)

        rankings = [None] * len(region_images)
        for matcher, cell_numbers in ((self.color_matcher, color_cells),
                                      (self.embedding_matcher, embedding_cells)):
            ranked = matcher.rank_batch([region_images[i] for i in cell_numbers],
                                        positions and [positions[i] for i in cell_numbers])
            for i, ranking in zip(cell_numbers, ranked):
                rankings[i] = ranking

        # Both matchers share one avoidance object, so either one works here.
        return choose_in_order(self.color_matcher.avoidance, rankings, positions)

    def stats(self):
        """Summary of routing decisions made so far -- useful for tuning variance_threshold."""
        if not self._variances:
            return {}

        arr = np.array(self._variances)
        return {
            "cells_seen": len(arr),
            "color_matched": self._color_count,
            "embedding_matched": self._embedding_count,
            "variance_min": float(arr.min()),
            "variance_median": float(np.median(arr)),
            "variance_max": float(arr.max()),
            "variance_threshold": self.variance_threshold,
        }


def build_hybrid_matcher(avoidance, lookahead_k, embedding_extractor, color_space="rgb",
                         variance_threshold=None, variance_percentile=DEFAULT_VARIANCE_PERCENTILE,
                         variance_floor=DEFAULT_VARIANCE_FLOOR):
    from mosaica.matching.color_matcher import build_color_matcher
    from mosaica.matching.embedding_matcher import build_embedding_matcher

    # Both matchers get the SAME avoidance object. With one each, a tile
    # placed by the color matcher could be reused right away by the embedding
    # matcher, because neither would know about the other's picks.
    return HybridMatcher(
        build_color_matcher(avoidance, lookahead_k, color_space),
        build_embedding_matcher(avoidance, lookahead_k, embedding_extractor),
        variance_threshold, variance_percentile, variance_floor,
    )
