"""
Photo-tile rendering: each cell is replaced by a real codebook image, chosen
by a matcher (color, embedding or hybrid).
"""

import numpy as np
from PIL import Image

from mosaica.rendering.base import Renderer


def mean_color(image):
    return np.asarray(image).reshape(-1, 3).mean(axis=0)


class PhotoTileRenderer(Renderer):
    def __init__(self, matcher, tiles, color_shift=0.0):
        """
        matcher: a fitted matcher (matcher.fit(tiles) already called)
        tiles: the photos to draw, in the same order the matcher was fit on.
            They may be larger than the ones used for matching.
        color_shift: 0 to 1. Moves each tile's average color this fraction of
            the way towards its cell's average color. The picture gets closer
            to the target, but the tiles are less like your real photos.
        """
        self.matcher = matcher
        self.tiles = tiles
        self.color_shift = color_shift
        self.choices = []  # tile number used for each cell so far, in order

        self._tile_means = [mean_color(tile) for tile in tiles]

    def prepare(self, region_images):
        self.matcher.prepare(region_images)

    def render(self, region_image, position=None):
        return self.render_batch([region_image], [position])[0]

    def render_batch(self, region_images, positions=None):
        """
        The pipeline uses this instead of calling render() once per cell,
        because the matcher can process many cells per CNN call.
        """
        indices = self.matcher.query_batch(region_images, positions)
        self.choices.extend(indices)
        return [self._draw(idx, region) for idx, region in zip(indices, region_images)]

    def _draw(self, idx, region_image):
        tile = self.tiles[idx]
        if self.color_shift == 0:
            return tile
        shift = self.color_shift * (mean_color(region_image) - self._tile_means[idx])
        shifted = np.asarray(tile, dtype=np.float64) + shift
        return Image.fromarray(np.clip(np.rint(shifted), 0, 255).astype(np.uint8))
