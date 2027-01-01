"""
Photo-tile rendering: each cell is replaced by a real codebook image, chosen
by a matcher (color, embedding or hybrid).
"""

from collections import Counter

import numpy as np
from PIL import Image

from mosaica.rendering.base import Renderer


def mean_color(image):
    return np.asarray(image).reshape(-1, 3).mean(axis=0)


class PhotoTileRenderer(Renderer):
    def __init__(self, matcher, tiles, color_shift=0.0, photo_of=None, photos=None):
        """
        matcher: a fitted matcher (matcher.fit(tiles) already called)
        tiles: the photos to draw, in the same order the matcher was fit on.
            They may be larger than the ones used for matching.
        color_shift: 0 to 1. Moves each tile's average color this fraction of
            the way towards its cell's average color. The picture gets closer
            to the target, but the tiles are less like your real photos.
        photo_of, photos: which photo each tile was cut from, and the photos'
            file names (see Codebook in codebook/loader.py). Default: each
            tile is its own photo.
        """
        self.matcher = matcher
        self.tiles = tiles
        self.color_shift = color_shift
        self.photo_of = list(range(len(tiles))) if photo_of is None else photo_of
        self.photos = photos or [f"photo {i}" for i in range(len(tiles))]
        self.tile_at = {}  # position -> tile number drawn there; see Cell.position in core/grid.py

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
        if positions is not None:
            self.tile_at.update(zip(positions, indices))
        return [self._draw(idx, region) for idx, region in zip(indices, region_images)]

    def tile_grid(self):
        """
        The tile number in every cell, as a 2-D array. If some cells are cut
        into quarters, it has one number for every quarter of a cell.
        """
        columns, rows = (1 + max(position[i] for position in self.tile_at) for i in (0, 1))
        if all(len(position) == 2 for position in self.tile_at):
            return np.array([[self.tile_at[x, y] for x in range(columns)] for y in range(rows)])

        grid = np.zeros((2 * rows, 2 * columns), dtype=int)
        for (x, y, *part), tile in self.tile_at.items():
            if part:
                grid[2 * y + part[0] // 2, 2 * x + part[0] % 2] = tile
            else:
                grid[2 * y:2 * y + 2, 2 * x:2 * x + 2] = tile
        return grid

    def photo_grid(self):
        """The same, but with photo numbers: all crops of one photo count as that photo."""
        return np.array(self.photo_of)[self.tile_grid()]

    def photo_counts(self):
        """(file name, times used) for every photo, most used first. Unused photos have 0."""
        used = Counter(self.photo_of[tile] for tile in self.tile_at.values())
        return sorted(((name, used[i]) for i, name in enumerate(self.photos)), key=lambda pair: -pair[1])

    def _draw(self, idx, region_image):
        tile = self.tiles[idx]
        if self.color_shift == 0:
            return tile
        shift = self.color_shift * (mean_color(region_image) - self._tile_means[idx])
        shifted = np.asarray(tile, dtype=np.float64) + shift
        return Image.fromarray(np.clip(np.rint(shifted), 0, 255).astype(np.uint8))
