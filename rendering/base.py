"""
A Renderer decides what actually gets drawn into a grid cell. This is the
seam between "color-block mosaic" and "photo mosaic" — the pipeline doesn't
know or care which one it's using.
"""

from abc import ABC, abstractmethod


class Renderer(ABC):
    def plan_layout(self, cell_colors, on_face, no_large_photos, margin=0):
        """
        Called first. A renderer that draws some photos over several cells decides
        here where they go, and returns the cells they cover as a set of (column, row).

        cell_colors: average color of every cell in Lab, [row, column, 3].
        on_face: True for the cells on a face, [row, column], and for those that are cut off in print.
        no_large_photos: also True for the cells close to a head, where no large photo may go.
        margin: how many cells are cut off in print at each edge.
        """
        return set()

    def add_unused_photos(self):
        """
        Called when every cell has its tile. A renderer that must use every photo
        changes some tiles here, and returns the (column, row) of those cells.
        """
        return []

    def draw_large_photos(self, output):
        """Called last, after the overlay: draw them into the finished picture."""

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
