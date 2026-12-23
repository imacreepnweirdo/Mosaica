"""
Photo-tile rendering — each cell is replaced by a real codebook image,
chosen by a Matcher (color-based today, embedding-based later).
"""

from mosaica.rendering.base import Renderer


class PhotoTileRenderer(Renderer):
    def __init__(self, matcher, tiles):
        """
        matcher: a fitted NearestNeighborMatcher (matcher.fit(tiles) already called)
        tiles: the same list of PIL Images the matcher was fit on
        """
        self.matcher = matcher
        self.tiles = tiles

    def render(self, region_image):
        idx = self.matcher.query(region_image)
        return self.tiles[idx]

    def render_batch(self, region_images):
        """
        Optional batched path: the pipeline uses this instead of calling
        render() once per cell when it's available, since matcher.query_batch()
        can process expensive feature extraction (e.g. a CNN forward pass)
        for many cells in one call instead of one at a time.
        """
        indices = self.matcher.query_batch(region_images)
        return [self.tiles[idx] for idx in indices]
