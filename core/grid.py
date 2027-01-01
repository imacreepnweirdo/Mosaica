"""
Splits a target image into a grid of cells. This is the one piece of logic
every mosaic mode needs, regardless of what ends up drawn in each cell.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from mosaica.core.color import rgb_to_lab


@dataclass(frozen=True)
class Cell:
    """
    One grid cell's position, in both grid coordinates and pixel bounds.

    part: None for a whole cell. Cells on small faces are cut into quarters,
        numbered 0 and 1 at the top, 2 and 3 at the bottom.
    """

    gx: int
    gy: int
    left: float
    top: float
    right: float
    bottom: float
    part: Optional[int] = None

    @property
    def position(self):
        """How matchers and renderers tell cells apart: (column, row), or (column, row, part) for a quarter."""
        return (self.gx, self.gy) if self.part is None else (self.gx, self.gy, self.part)

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top


def grid_dimensions(image_width, image_height, cell_width, cell_height):
    """How many whole cells fit across and down the image."""

    grid_width = image_width // cell_width
    grid_height = image_height // cell_height
    return grid_width, grid_height


def gridded_size(width, height, cell_width, cell_height, enlargement=1, tiles_across=None):
    """
    The size a photo is scaled to before it is cut into cells.

    tiles_across: make the picture exactly this many cells wide, whatever the
        photo's size. The height is rounded to whole cells, so nothing is cut
        off at the edges; the picture's shape changes by half a cell at most.
    """
    if tiles_across is None:
        return width * enlargement, height * enlargement
    new_width = tiles_across * cell_width
    rows = max(1, round(new_width * height / width / cell_height))
    return new_width, rows * cell_height


def iter_cells(image_width, image_height, cell_width, cell_height):
    """
    Yield every Cell in the grid, left-to-right, top-to-bottom.
    Any leftover partial row/column at the edges is simply dropped, matching
    the behavior of the original pixel-mosaic script.
    """

    grid_width, grid_height = grid_dimensions(image_width, image_height, cell_width, cell_height)

    for gy in range(grid_height):
        for gx in range(grid_width):
            left = gx * cell_width
            top = gy * cell_height
            yield Cell(gx, gy, left, top, left + cell_width, top + cell_height)


def is_in_oval(x, y, box):
    """Is the point in the oval that just fits in the box?"""
    across = (x - (box.left + box.right) / 2) / (box.right - box.left)
    down = (y - (box.top + box.bottom) / 2) / (box.bottom - box.top)
    return across ** 2 + down ** 2 <= 0.5 ** 2


def split_cells(cells, areas, image_width, image_height):
    """
    Cut the cells on small faces into quarters.

    areas: boxes around the faces, with left, top, right and bottom as parts of
        the image. A cell is cut if its middle is in the oval inside a box. An
        oval follows the head, so the change of tile size is hard to see.
    """

    result = []
    for cell in cells:
        x, y = (cell.left + cell.right) / 2, (cell.top + cell.bottom) / 2
        if any(is_in_oval(x / image_width, y / image_height, area) for area in areas):
            for part, (left, top) in enumerate([(cell.left, cell.top), (x, cell.top), (cell.left, y), (x, y)]):
                result.append(Cell(cell.gx, cell.gy, left, top,
                                   left + cell.width / 2, top + cell.height / 2, part))
        else:
            result.append(cell)
    return result


def cell_colors(image, cell_width, cell_height):
    """The average color of every cell in Lab, as an array [row, column, 3]."""
    columns, rows = grid_dimensions(image.width, image.height, cell_width, cell_height)
    covered = image.crop((0, 0, columns * cell_width, rows * cell_height))
    return rgb_to_lab(np.asarray(covered.reduce((cell_width, cell_height)), dtype=float))


def crop_cell(image: Image.Image, cell: Cell) -> Image.Image:
    """Crop out the region of `image` that a given Cell covers."""
    box = (cell.left, cell.top, cell.right, cell.bottom)
    if cell.part is None:
        return image.crop(box)
    # Matchers want regions of one size, so a quarter is enlarged to a whole
    # cell. BOX only repeats pixels, so its average color stays the same.
    return image.resize((round(2 * cell.width), round(2 * cell.height)), Image.BOX, box)


def canvas_size(image_width, image_height, cell_width, cell_height):
    """Pixel size of the output mosaic (grid_width*cell_width, grid_height*cell_height)."""
    grid_width, grid_height = grid_dimensions(image_width, image_height, cell_width, cell_height)
    return grid_width * cell_width, grid_height * cell_height
