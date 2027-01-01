"""
Large photos: the customer's starred photos, each drawn over several cells.

They are drawn as they are, without recoloring and without the overlay. So they
have to go where their own colors fit the target. They are also placed in
reading order: along lines, like words in a text, and spread evenly over the
picture. Inside a line a photo can move up or down a little to find better colors.
"""

from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mosaica.core.color import rgb_to_lab

SMALLEST = 3  # cells, across and down
EDGE = 2  # at least this many cells between a large photo and the edge of the mosaic
GAP = 3  # at least this many cells between two large photos

# What it costs to be one photo's turn too early or too late in the reading
# order, in Lab. Two turns cost four times as much, and so on.
SPREAD = 30.0
# And what it costs if a photo lies right next to the one before it. It gets less
# with the distance, and 0 if they are as far apart as in an even pattern.
TOO_CLOSE = 30.0

LEFT_OUT = 1e9  # "cost" of a photo without a place: more than anything else, so it only happens if it must


class LargePhoto(NamedTuple):
    photo: int  # photo number
    column: int  # of its top left cell
    row: int
    picture: Image.Image
    size: int  # in cells, across and down

    def cells(self):
        """(column, row) of the cells it covers."""
        return [(self.column + x, self.row + y) for y in range(self.size) for x in range(self.size)]

    def box(self, tile_width, tile_height):
        """(left, top, right, bottom) in the picture, in pixels. The size of a tile need not be a whole number."""
        return (round(self.column * tile_width), round(self.row * tile_height),
                round((self.column + self.size) * tile_width), round((self.row + self.size) * tile_height))


def size_in_cells(percent, columns):
    """How many cells wide a large photo is, if it should take this part of the picture's width."""
    return max(SMALLEST, round(percent / 100 * columns))


def color_costs(picture, cell_colors, size):
    """
    How badly a picture fits at every place: the average Lab difference between
    its size x size parts and the cells below them. costs[row, column] is for
    the top left cell.
    """
    parts = rgb_to_lab(np.asarray(picture.resize((size, size), Image.BOX), dtype=float))
    rows, columns = (length - size + 1 for length in cell_colors.shape[:2])
    return sum(np.linalg.norm(cell_colors[y:y + rows, x:x + columns] - parts[y, x], axis=2)
               for y in range(size) for x in range(size)) / size ** 2


def choose_size_and_places(pictures, cell_colors, blocked, size, edge=EDGE):
    """
    Like choose_places(), but if not all pictures fit, they all become smaller,
    one cell at a time. Returns (size, places).
    """
    best = None
    for smaller in range(size, SMALLEST - 1, -1):
        places = choose_places(pictures, cell_colors, blocked, smaller, edge)
        if best is None or places.count(None) < best[1].count(None):
            best = smaller, places
        if None not in places:
            break
    return best


def choose_places(pictures, cell_colors, blocked, size=SMALLEST, edge=EDGE):
    """
    Returns (column, row) for every picture, or None for those that do not fit.

    cell_colors: the target's average color in every cell, in Lab.
    blocked: True for the cells that must stay free, because of a head.
    size: how many cells wide and high a large photo is.
    edge: how many cells to stay away from the edge of the mosaic.
    """
    rows, columns = blocked.shape
    if not pictures or min(rows, columns) < size + 2 * edge:
        return [None] * len(pictures)

    costs = np.array([color_costs(picture, cell_colors, size) for picture in pictures])
    touches_blocked = np.lib.stride_tricks.sliding_window_view(blocked, (size, size)).any(axis=(2, 3))
    costs[:, touches_blocked] = np.inf
    costs[:, :edge] = costs[:, rows - edge - size + 1:] = np.inf
    costs[:, :, :edge] = costs[:, :, columns - edge - size + 1:] = np.inf

    if not np.isfinite(costs).any():
        return [None] * len(pictures)  # heads fill the whole picture

    # Few lines leave more room to move up and down, many lines hold more photos. Try them
    # all, but no higher lines than this: photos in one line then differ by up to one photo
    # height. With more, nobody could see which photo comes next.
    highest_line = 2 * size + GAP
    height = rows - 2 * edge + GAP  # the last line needs no gap below it
    most_lines = height // (size + GAP)
    fewest_lines = min(-(-height // highest_line), most_lines)  # -(-a // b) rounds up
    best_cost, best_places = np.inf, None
    for line_count in range(fewest_lines, most_lines + 1):
        edges = [edge + height * i // line_count for i in range(line_count + 1)]
        # The best row inside each line, for every photo and column
        lines = [costs[:, top:bottom - size - GAP + 1] for top, bottom in zip(edges, edges[1:])]
        cost_at = np.concatenate([line.min(axis=1) for line in lines], axis=1)
        row_at = np.concatenate([top + line.argmin(axis=1) for top, line in zip(edges, lines)], axis=1)

        even_distance = np.sqrt((~blocked).sum() / len(pictures))
        cost, places = _places_in_order(cost_at + _spread_costs(cost_at), row_at, costs.shape[2], size + GAP,
                                        even_distance)
        if cost < best_cost:
            best_cost = cost
            best_places = [None if place is None else (place % costs.shape[2], int(row_at[photo, place]))
                           for photo, place in enumerate(places)]
    return best_places


def _spread_costs(cost_at):
    """
    Number all free places in reading order. With 4 photos, the first one
    should be 1/8 of the way through them, then 3/8, 5/8 and 7/8. The further
    away from that, the higher the cost: [photo, place].
    """
    count = len(cost_at)
    is_free = np.isfinite(cost_at).any(axis=0)
    way = np.cumsum(is_free) / max(is_free.sum(), 1)
    wanted = (np.arange(count)[:, None] + 0.5) / count
    return SPREAD * ((way - wanted) * count) ** 2


def _places_in_order(cost_at, row_at, columns, step, even_distance):
    """
    The best places in reading order: place 0 is the left end of the first
    line, and each line has this many columns. Returns (total cost, a place or
    None for every photo).

    cost_at, row_at: [photo, place]. What a place costs, and its row in the grid.
    step: two photos in one line are at least this many columns apart.
    even_distance: photos that follow each other cost more if they are closer than this.

    This is dynamic programming. For one photo after the other, work out the
    lowest total cost so far if that photo is at place 0, 1, 2, ... For that it
    is enough to know the lowest cost for every place of the photo before it.
    """
    places = np.arange(cost_at.shape[1])
    line, column = places // columns, places % columns
    # is_allowed[before, after]: can the next photo be at `after` if the last one is at `before`?
    is_allowed = (line[:, None] < line) | ((line[:, None] == line) & (column - column[:, None] >= step))

    total = np.full(len(places), np.inf)  # the lowest cost if the last photo that has a place is at this one
    last_row = row_at[0]  # and its row there
    nobody = 0.0  # the cost if no photo has a place yet
    history = []
    for cost, rows in zip(cost_at, row_at):
        distance = np.hypot(column - column[:, None], rows - last_row[:, None])
        close = TOO_CLOSE * np.maximum(0, 1 - distance / even_distance) ** 2
        from_place = np.where(is_allowed, total[:, None] + close, np.inf)
        came_from = from_place.argmin(axis=0)
        lowest = from_place[came_from, places]
        is_first = nobody <= lowest
        placed = cost + np.where(is_first, nobody, lowest)

        left_out = total + LEFT_OUT
        is_placed = placed < left_out
        history.append((is_placed, np.where(is_first, -1, came_from)))
        total = np.where(is_placed, placed, left_out)
        last_row = np.where(is_placed, rows, last_row)
        nobody += LEFT_OUT

    # Walk back from the best end to find where every photo went.
    chosen = [None] * len(cost_at)
    place = int(total.argmin()) if total.min() < nobody else -1  # -1: before the first photo
    lowest_total = min(total.min(), nobody)
    for photo in reversed(range(len(cost_at))):
        is_placed, came_from = history[photo]
        if place >= 0 and is_placed[place]:
            chosen[photo] = place
            place = int(came_from[place])
    return lowest_total, chosen


def numbered_preview(mosaic, large_photos, columns, rows, width=1600):
    """A smaller copy of the mosaic with a frame and a number on every large photo."""
    scale = min(1, width / mosaic.width)
    preview = mosaic.resize((round(mosaic.width * scale), round(mosaic.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(preview)
    tile_size = preview.width / columns, preview.height / rows
    radius = max(11, 0.6 * tile_size[0])
    for number, large in enumerate(large_photos, start=1):
        box = large.box(*tile_size)
        draw.rectangle(box, outline="yellow", width=3)
        draw.circle(box[:2], radius, fill="yellow", outline="black")
        draw.text(box[:2], str(number), fill="black", anchor="mm", font=ImageFont.load_default(size=1.3 * radius))
    return preview
