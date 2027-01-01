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
    """
    Decides which candidate (of several ranked matches) to actually use.

    photo_of: which photo each tile was cut from, or None if every tile is
    its own photo. Repeats are about photos: two crops of one photo next to
    each other look like a repeat too.
    """

    photo_of = None

    def photo(self, tile):
        return tile if self.photo_of is None else self.photo_of[tile]

    @abstractmethod
    def choose(self, ranked_candidate_ids, distances=None, position=None):
        """
        ranked_candidate_ids: list of tile indices, best match first.
        distances: how far each candidate is from the cell, in the same order.
        position: the cell's (column, row) in the grid.

        Simple strategies ignore the last two.
        """
        raise NotImplementedError

    def place(self, position, photo):
        """Remember a photo that somebody else has put there, such as a large one."""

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
        self.soft_order = None  # a SoftOrder from soft_order.py, if wanted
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

    def set_soft_order(self, soft_order):
        self.soft_order = soft_order

    def rank_batch(self, region_images, positions=None):
        """
        For each image, its closest tiles: a pair (tile indices, distances),
        both ordered best match first.

        positions: (column, row) of each image, only needed for the soft order.

        Has no memory: each image's ranking depends on that image alone, so
        any number of images can be ranked together. That is much faster for
        a CNN, which handles many images per call far more efficiently than
        one at a time.
        """
        if self._tree is None:
            raise RuntimeError("Matcher.fit() must be called before querying")
        if not region_images:
            return []

        k = min(self.lookahead_k, self._n_tiles)
        features = self.feature_extractor.extract_batch(region_images)
        if self.soft_order and positions is not None:
            # The order can move any tile to the front, so look at all of them, not only at the k closest.
            distances, candidate_idxs = self._tree.query(features, k=self._n_tiles)
            distances = np.reshape(distances, (len(region_images), self._n_tiles))
            candidate_idxs = np.reshape(candidate_idxs, distances.shape)
            columns = np.array([[position[0]] for position in positions])
            distances = distances + self.soft_order.penalty(
                candidate_idxs, columns, distances.mean(axis=1, keepdims=True))
            best = np.argsort(distances, axis=1, kind="stable")[:, :k]
            distances = np.take_along_axis(distances, best, axis=1)
            candidate_idxs = np.take_along_axis(candidate_idxs, best, axis=1)
        else:
            distances, candidate_idxs = self._tree.query(features, k=k)

        # With k == 1 scipy drops the second dimension; put it back.
        shape = (len(region_images), k)
        return list(zip(np.reshape(candidate_idxs, shape).tolist(), np.reshape(distances, shape).tolist()))

    def prepare(self, region_images):
        """Called once with every cell of the picture. Only the hybrid matcher needs it."""

    def query(self, region_image, position=None):
        """region_image: a PIL Image cropped from the target -> best tile index."""
        return self.query_batch([region_image], [position])[0]

    def query_batch(self, region_images, positions=None):
        """
        Same result as calling query() once per image in order, only faster.

        Ranking is done for all images at once. Choosing remembers earlier
        picks, so it still runs one image at a time, in order.
        """
        return choose_in_order(self.avoidance, self.rank_batch(region_images, positions), positions)


def choose_in_order(avoidance, rankings, positions=None):
    """Pick one tile per cell, one cell at a time, so avoidance sees picks in grid order."""
    if positions is None:
        positions = [None] * len(rankings)
    return [avoidance.choose(tile_ids, distances, position)
            for (tile_ids, distances), position in zip(rankings, positions)]
