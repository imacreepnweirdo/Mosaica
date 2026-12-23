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

    def __init__(self, color_matcher, embedding_matcher, variance_threshold=300.0):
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
        variance = region_variance(region_image)
        self._variances.append(variance)

        if variance < self.variance_threshold:
            self._color_count += 1
            return self.color_matcher.query(region_image)
        else:
            self._embedding_count += 1
            return self.embedding_matcher.query(region_image)

    def query_batch(self, region_images):
        """
        Same principle as NearestNeighborMatcher.query_batch(): identical
        result to calling query() once per image, but the expensive half
        (embedding matching) runs as one batched CNN call instead of one
        call per textured cell in the batch.

        Variance is cheap to compute (no CNN involved), so it's still done
        per-image; only the routed-to sub-matcher's work gets batched.
        """
        if not region_images:
            return []

        variances = [region_variance(img) for img in region_images]
        self._variances.extend(variances)

        color_positions, color_regions = [], []
        embedding_positions, embedding_regions = [], []

        for i, (img, variance) in enumerate(zip(region_images, variances)):
            if variance < self.variance_threshold:
                color_positions.append(i)
                color_regions.append(img)
            else:
                embedding_positions.append(i)
                embedding_regions.append(img)

        self._color_count += len(color_regions)
        self._embedding_count += len(embedding_regions)

        results = [None] * len(region_images)

        # NOTE: color and embedding results are computed in two separate
        # batches below rather than strictly interleaved in original cell
        # order. Because color_matcher and embedding_matcher share one
        # AvoidanceStrategy (see build_hybrid_matcher), the *set* of
        # recently-used tiles each choice avoids is still correct either
        # way, but the exact tie-breaking order can differ slightly from
        # the non-batched query() path when both matchers are active in the
        # same neighborhood. This does not affect correctness (repeat
        # avoidance still works), only which specific tile gets picked in
        # rare near-tie cases.
        if color_regions:
            color_results = self.color_matcher.query_batch(color_regions)
            for pos, result in zip(color_positions, color_results):
                results[pos] = result

        if embedding_regions:
            embedding_results = self.embedding_matcher.query_batch(embedding_regions)
            for pos, result in zip(embedding_positions, embedding_results):
                results[pos] = result

        return results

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


def build_hybrid_matcher(avoid_repeat_within=6, lookahead_k=8, variance_threshold=300.0, embedding_model=None):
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
        feature_extractor=EmbeddingFeatureExtractor(model=embedding_model), avoidance=shared_avoidance, lookahead_k=k,
    )

    return HybridMatcher(color_matcher, embedding_matcher, variance_threshold=variance_threshold)
