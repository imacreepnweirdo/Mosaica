"""
A Renderer decides what actually gets drawn into a grid cell. This is the
seam between "color-block mosaic" and "photo mosaic" — the pipeline doesn't
know or care which one it's using.
"""

from abc import ABC, abstractmethod


class Renderer(ABC):
    def prepare(self, region_images):
        """
        Called once before rendering, with every cell of the target in grid
        order. For renderers that must see the whole picture first; most do not.
        """

    @abstractmethod
    def render(self, region_image, position=None):
        """
        region_image: PIL Image cropped from the target at this cell's location.
        position: the cell's (column, row) in the grid; most renderers ignore it.
        Returns: a PIL Image, tile-sized, to paste in the output at the same position.
        """
        raise NotImplementedError
