"""
Generic nearest-neighbor tile matching.

The design deliberately separates two concerns that are easy to conflate:

  1. FeatureExtractor  — turns an image into a vector ("what does it look
                          like, numerically?"). Swappable: mean color today,
                          a CNN embedding later. This is the only thing that
                          changes between color-matching and embedding-matching.

  2. AvoidanceStrategy — given a ranked list of candidate matches, decides
                          which one to actually use (e.g. skip ones used too
                          recently). Independent of what kind of feature
                          vector produced the ranking.

NearestNeighborMatcher combines any FeatureExtractor + any AvoidanceStrategy
into a working matcher. color_matcher.py and (later) embedding_matcher.py are
just convenience constructors around this one class.
"""

from abc import ABC, abstractmethod
import numpy as np
from scipy.spatial import cKDTree

from mosaica.codebook import cache as feature_cache


class FeatureExtractor(ABC):
    """Turns images into feature vectors used for similarity search."""

    @abstractmethod
    def extract_batch(self, images):
        """images: list of PIL Images -> (N, D) numpy array."""
        raise NotImplementedError

    def extract_one(self, image):
        """Convenience wrapper for a single image -> (D,) numpy array."""
        return self.extract_batch([image])[0]


class AvoidanceStrategy(ABC):
    """Decides which candidate (of several ranked matches) to actually use."""

    @abstractmethod
    def choose(self, ranked_candidate_ids):
        """ranked_candidate_ids: list of tile indices, best match first."""
        raise NotImplementedError

    def reset(self):
        pass


class NearestNeighborMatcher:
    """
    Fits a FeatureExtractor over a codebook of tiles, then finds the closest
    tile to any query region, using an AvoidanceStrategy to pick among the
    top-k closest when the single best match isn't a good idea (e.g. reused
    too recently).
    """

    def __init__(self, feature_extractor: FeatureExtractor, avoidance: AvoidanceStrategy, lookahead_k=8):
        self.feature_extractor = feature_extractor
        self.avoidance = avoidance
        self.lookahead_k = lookahead_k
        self._tree = None
        self._n_tiles = 0

    def fit(self, tiles, cache_dir=None, cache_key=None):
        """
        tiles: list of PIL Images (the codebook, already tile-sized).

        cache_dir/cache_key: optional — if both are given, extracted features
        are cached to disk under that key and reused on the next run instead
        of being recomputed. Cheap extractors (mean color) don't need this;
        expensive ones (a CNN forward pass per image) benefit a lot.
        """

        features = None

        if cache_dir and cache_key:
            features = feature_cache.load(cache_dir, cache_key)
            if features is not None:
                print(f"[matcher] loaded cached features ({len(tiles)} tiles)")

        if features is None:
            features = self.feature_extractor.extract_batch(tiles)
            if cache_dir and cache_key:
                feature_cache.save(cache_dir, cache_key, features)

        self._tree = cKDTree(features)
        self._n_tiles = len(tiles)
        self.avoidance.reset()

    def query(self, region_image):
        """region_image: a PIL Image cropped from the target -> best tile index."""
        if self._tree is None:
            raise RuntimeError("Matcher.fit() must be called before query()")

        k = min(self.lookahead_k, self._n_tiles)
        feature = self.feature_extractor.extract_one(region_image)
        _, candidate_idxs = self._tree.query(feature, k=k)
        candidate_idxs = np.atleast_1d(candidate_idxs).tolist()

        return self.avoidance.choose(candidate_idxs)

    def query_batch(self, region_images):
        """
        Same result as calling query() once per image in order, but the
        (potentially expensive) feature extraction runs as ONE batched call
        instead of one call per image. This matters a lot for a CNN feature
        extractor: a neural network processes many images per forward pass
        far more efficiently than the same images one at a time (much better
        hardware utilization, especially on a GPU, but noticeably faster on
        CPU too since per-call Python/framework overhead is paid once for
        the whole batch instead of once per image).

        The nearest-neighbor search and avoidance logic still run per-image,
        in order, using the same shared state query() would use — so the
        sequence of chosen tile indices is identical either way. Batching
        changes performance, never the result.
        """
        if self._tree is None:
            raise RuntimeError("Matcher.fit() must be called before query_batch()")
        if not region_images:
            return []

        k = min(self.lookahead_k, self._n_tiles)
        features = self.feature_extractor.extract_batch(region_images)

        # cKDTree.query accepts a whole array of query points at once and
        # searches them together, rather than one Python-level call per
        # point -- a second, smaller batching win on top of the feature
        # extraction batching above.
        _, candidate_idxs = self._tree.query(features, k=k)
        candidate_idxs = np.atleast_2d(candidate_idxs)
        if candidate_idxs.shape[0] != len(region_images):
            # k == 1 with a single query can come back as a 1D column;
            # atleast_2d() would then produce (1, N) instead of (N, 1).
            candidate_idxs = candidate_idxs.reshape(len(region_images), -1)

        return [self.avoidance.choose(row.tolist()) for row in candidate_idxs]
