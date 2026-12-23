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

# The one place this default lives; config.py and cli.py import it from here.
DEFAULT_VARIANCE_THRESHOLD = 3000.0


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

    def __init__(self, color_matcher, embedding_matcher, variance_threshold=DEFAULT_VARIANCE_THRESHOLD):
        if color_matcher.avoidance is not embedding_matcher.avoidance:
            raise ValueError("both matchers must share one AvoidanceStrategy")

        self.color_matcher = color_matcher
        self.embedding_matcher = embedding_matcher
        self.variance_threshold = variance_threshold

        self._variances = []
        self._color_count = 0
        self._embedding_count = 0

    def fit(self, tiles, cache_dir=None, cache_key=None):
        # Color matching is cheap -- no caching needed.
        self.color_matcher.fit(tiles)
        # Embedding matching is expensive -- cache codebook features.
        self.embedding_matcher.fit(tiles, cache_dir=cache_dir, cache_key=cache_key)

    def query(self, region_image):
        """region_image: a PIL Image cropped from the target -> best tile index."""
        return self.query_batch([region_image])[0]

    def query_batch(self, region_images):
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

        variances = [region_variance(img) for img in region_images]
        self._variances.extend(variances)

        color_positions = [i for i, v in enumerate(variances) if v < self.variance_threshold]
        embedding_positions = [i for i, v in enumerate(variances) if v >= self.variance_threshold]
        self._color_count += len(color_positions)
        self._embedding_count += len(embedding_positions)

        rankings = [None] * len(region_images)
        for matcher, positions in ((self.color_matcher, color_positions),
                                   (self.embedding_matcher, embedding_positions)):
            ranked = matcher.rank_batch([region_images[i] for i in positions])
            for position, ranking in zip(positions, ranked):
                rankings[position] = ranking

        # Both matchers share one avoidance object, so either one works here.
        avoidance = self.color_matcher.avoidance
        return [avoidance.choose(ranking) for ranking in rankings]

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


def build_hybrid_matcher(avoid_repeat_within=6, lookahead_k=8, variance_threshold=DEFAULT_VARIANCE_THRESHOLD,
                         embedding_extractor=None):
    from mosaica.matching.base import NearestNeighborMatcher
    from mosaica.matching.color_matcher import ColorFeatureExtractor
    from mosaica.matching.embedding_matcher import EmbeddingFeatureExtractor
    from mosaica.matching.strategies import CooldownAvoidance, NoAvoidance

    # Shared avoidance state: a single mosaic run uses BOTH matchers,
    # routed per cell. If each matcher tracked its own "recently used"
    # cooldown independently, a tile placed via the color path could be
    # immediately reused via the embedding path right after (or vice
    # versa), silently defeating repeat-avoidance. Sharing one avoidance
    # instance means "recently used" means globally recently used,
    # regardless of which path placed it.
    shared_avoidance = CooldownAvoidance(avoid_repeat_within) if avoid_repeat_within > 0 else NoAvoidance()
    k = max(lookahead_k, avoid_repeat_within + 1)

    color_matcher = NearestNeighborMatcher(
        feature_extractor=ColorFeatureExtractor(), avoidance=shared_avoidance, lookahead_k=k,
    )
    embedding_matcher = NearestNeighborMatcher(
        feature_extractor=embedding_extractor or EmbeddingFeatureExtractor(), avoidance=shared_avoidance, lookahead_k=k,
    )

    return HybridMatcher(color_matcher, embedding_matcher, variance_threshold=variance_threshold)
