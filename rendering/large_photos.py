"""
Large photos: the customer's starred photos, each drawn over 3 x 3 cells.

They are drawn as they are, without recoloring and without the overlay. So they
have to go where their own colors fit the target. They are also placed in
reading order: along lines, like words in a text. Inside a line a photo can
still move up or down a little to find better colors.
"""

from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mosaica.core.color import rgb_to_lab

SIZE = 3  # cells, across and down
EDGE = 2  # at least this many cells between a large photo and the edge of the mosaic
GAP = 3  # at least this many cells between two large photos
LINE = 2 * SIZE + GAP  # height of a line, at most: photos in one line then differ by up to one photo height

LEFT_OUT = 1e6  # "cost" of a photo without a place: more than any color difference, so it only happens if it must


class LargePhoto(NamedTuple):
    photo: int  # photo number
    column: int  # of its top left cell
    row: int
    picture: Image.Image

    def cells(self):
        """(column, row) of the cells it covers."""
        return [(self.column + x, self.row + y) for y in range(SIZE) for x in range(SIZE)]


def color_costs(picture, cell_colors):
    """
    How badly a picture fits at every place: the average Lab difference between
    its 3 x 3 parts and the cells below them. costs[row, column] is for the top
    left cell.
    """
    parts = rgb_to_lab(np.asarray(picture.resize((SIZE, SIZE), Image.BOX), dtype=float))
    rows, columns = (length - SIZE + 1 for length in cell_colors.shape[:2])
    return sum(np.linalg.norm(cell_colors[y:y + rows, x:x + columns] - parts[y, x], axis=2)
               for y in range(SIZE) for x in range(SIZE)) / SIZE ** 2


def choose_places(pictures, cell_colors, blocked):
    """
    Returns (column, row) for every picture, or None for those that do not fit.

    cell_colors: the target's average color in every cell, in Lab.
    blocked: True for the cells that must stay free, because of a face.
    """
    rows, columns = blocked.shape
    if not pictures or min(rows, columns) < SIZE + 2 * EDGE:
        return [None] * len(pictures)

    costs = np.array([color_costs(picture, cell_colors) for picture in pictures])
    touches_blocked = np.lib.stride_tricks.sliding_window_view(blocked, (SIZE, SIZE)).any(axis=(2, 3))
    costs[:, touches_blocked] = np.inf
    costs[:, :EDGE] = costs[:, rows - EDGE - SIZE + 1:] = np.inf
    costs[:, :, :EDGE] = costs[:, :, columns - EDGE - SIZE + 1:] = np.inf

    # Few lines leave more room to move up and down, many lines hold more photos. Try them
    # all, but no higher lines: then nobody could see any more which photo comes next.
    height = rows - 2 * EDGE + GAP  # the last line needs no gap below it
    most_lines = height // (SIZE + GAP)
    fewest_lines = min(-(-height // LINE), most_lines)  # -(-a // b) rounds up
    best_cost, best_places = np.inf, None
    for line_count in range(fewest_lines, most_lines + 1):
        edges = [EDGE + height * i // line_count for i in range(line_count + 1)]
        cost, places = _place_on_lines(costs, edges)
        if cost < best_cost:
            best_cost, best_places = cost, places
    return best_places


def _place_on_lines(costs, edges):
    """
    The best places if line i goes from row edges[i] to edges[i + 1]. Returns
    (total cost, list of places).

    This is dynamic programming. Number all places in reading order. For one
    photo after the other, work out the lowest total cost so far if that photo
    is at place 0, 1, 2, ... For that it is enough to know the lowest cost of
    the photos before it, up to the last place that leaves a gap.
    """
    photo_count, _, columns = costs.shape
    # The best row inside each line, for every photo and column
    lines = [costs[:, top:bottom - SIZE - GAP + 1] for top, bottom in zip(edges, edges[1:])]
    cost_at = np.concatenate([line.min(axis=1) for line in lines], axis=1)
    row_at = np.concatenate([top + line.argmin(axis=1) for top, line in zip(edges, lines)], axis=1)

    places = np.arange(cost_at.shape[1])
    column = places % columns
    # How many of the places (in reading order) the photo before this one can be at
    allowed_before = places - column + np.maximum(column - SIZE - GAP + 1, 0)

    # total[0]: no photo has a place yet. total[1 + p]: the last photo with a place is at p.
    total = np.full(len(places) + 1, np.inf)
    total[0] = 0
    history = []
    for cost in cost_at:
        lowest = np.minimum.accumulate(total)
        is_new = np.concatenate([[True], total[1:] < lowest[:-1]])
        lowest_at = np.maximum.accumulate(np.where(is_new, np.arange(len(total)), 0))

        left_out = total + LEFT_OUT
        placed = np.concatenate([[np.inf], cost + lowest[allowed_before]])
        came_from = np.concatenate([[0], lowest_at[allowed_before]])
        history.append((placed < left_out, came_from))
        total = np.minimum(placed, left_out)

    # Walk back from the best end to find where every photo went.
    chosen = [None] * photo_count
    state = best = int(total.argmin())
    for photo in reversed(range(photo_count)):
        is_placed, came_from = history[photo]
        if is_placed[state]:
            place = state - 1
            chosen[photo] = (int(column[place]), int(row_at[photo, place]))
            state = int(came_from[state])
    return total[best], chosen


def numbered_preview(mosaic, large_photos, tile_size, width=1600):
    """A smaller copy of the mosaic with a frame and a number on every large photo."""
    scale = min(1, width / mosaic.width)
    preview = mosaic.resize((round(mosaic.width * scale), round(mosaic.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(preview)
    tile_width, tile_height = tile_size[0] * scale, tile_size[1] * scale
    radius = max(11, 0.6 * tile_width)
    for number, large in enumerate(large_photos, start=1):
        left, top = large.column * tile_width, large.row * tile_height
        draw.rectangle((left, top, left + SIZE * tile_width, top + SIZE * tile_height), outline="yellow", width=3)
        draw.circle((left, top), radius, fill="yellow", outline="black")
        draw.text((left, top), str(number), fill="black", anchor="mm", font=ImageFont.load_default(size=1.3 * radius))
    return preview
