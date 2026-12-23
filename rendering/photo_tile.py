"""
Photo-tile rendering: each cell is replaced by a real codebook image, chosen
by a matcher (color, embedding or hybrid).
"""

from mosaica.rendering.base import Renderer


class PhotoTileRenderer(Renderer):
    def __init__(self, matcher, tiles):
        """
        matcher: a fitted matcher (matcher.fit(tiles) already called)
        tiles: the same list of PIL Images the matcher was fit on
        """
        self.matcher = matcher
        self.tiles = tiles
        self.choices = []  # tile number used for each cell so far, in order

    def render(self, region_image):
        return self.render_batch([region_image])[0]

    def render_batch(self, region_images):
        """
        The pipeline uses this instead of calling render() once per cell,
        because the matcher can process many cells per CNN call.
        """
        indices = self.matcher.query_batch(region_images)
        self.choices.extend(indices)
        return [self.tiles[idx] for idx in indices]
