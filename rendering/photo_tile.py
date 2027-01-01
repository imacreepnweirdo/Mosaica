"""
Photo-tile rendering: each cell is replaced by a real codebook image, chosen
by a matcher (color, embedding or hybrid).
"""

import math
from collections import Counter

import numpy as np
from PIL import Image

from mosaica.core.color import rgb_to_lab
from mosaica.rendering.base import Renderer
from mosaica.rendering.large_photos import EDGE, SMALLEST, LargePhoto, choose_size_and_places


def mean_color(image):
    return np.asarray(image).reshape(-1, 3).mean(axis=0)


class PhotoTileRenderer(Renderer):
    def __init__(self, matcher, tiles, color_shift=0.0, photo_of=None, photos=None, starred=(),
                 photo_order=None, soft_order=None, large_size=SMALLEST):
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
        starred: (photo number, picture) of each photo to draw large, in order.
        photo_order: photo numbers, first one first. Then every photo is used at least once,
            or the first ones if there are too many. None = unused photos stay unused.
        soft_order: the matcher's SoftOrder, if it has one.
        large_size: how many cells wide and high a starred photo is, if they all fit.
        """
        self.matcher = matcher
        self.tiles = tiles
        self.color_shift = color_shift
        self.photo_of = list(range(len(tiles))) if photo_of is None else photo_of
        self.photos = photos or [f"photo {i}" for i in range(len(tiles))]
        self.tile_at = {}  # position -> tile number drawn there; see Cell.position in core/grid.py

        self.starred = starred
        self.photo_order = photo_order
        self.soft_order = soft_order
        self.large_size = large_size
        self.large_photos = []  # where they went: a list of LargePhoto, in reading order

        self._tile_means = [mean_color(tile) for tile in tiles]

    def plan_layout(self, cell_colors, on_face, no_large_photos, margin=0):
        self._cell_colors, self._on_face = cell_colors, on_face
        if self.soft_order:
            self.soft_order.columns = on_face.shape[1]
        wanted_size = self.large_size
        self.large_size, places = choose_size_and_places(
            [picture for _, picture in self.starred], cell_colors, no_large_photos, wanted_size, EDGE + margin)
        self.large_photos = [LargePhoto(photo, *place, picture, self.large_size)
                             for (photo, picture), place in zip(self.starred, places) if place]
        for large in self.large_photos:
            for cell in large.cells():
                self.matcher.avoidance.place(cell, large.photo)  # no small tile of this photo next to it

        if self.large_photos:
            print(f"[large] starred photos cover {self.large_size} x {self.large_size} cells each"
                  + (f", smaller than the {wanted_size} x {wanted_size} asked for, because more of them fit that way"
                     if self.large_size < wanted_size else ""))
        for number, large in enumerate(self.large_photos, start=1):
            print(f"[large] {number}: {self.photos[large.photo]} at column {large.column + 1}, row {large.row + 1}")
        too_many = [self.photos[photo] for (photo, _), place in zip(self.starred, places) if not place]
        if too_many:
            print(f"[large] warning: only {len(self.large_photos)} of the {len(self.starred)} starred photos fit beside the "
                  f"heads, even at the smallest size. These stay normal tiles: {', '.join(too_many)}. To fit more, "
                  "choose a main photo with more space around the people, star fewer photos, or use more --tiles-across.")
        covered = {cell for large in self.large_photos for cell in large.cells()}

        # Enough room for every photo? Say so now, because drawing takes a while.
        places = on_face.size - int(on_face.sum()) - len(covered)
        small_photos = len(self.photos) - len(self.large_photos)
        if self.photo_order is not None and small_photos > places:
            across = math.ceil(on_face.shape[1] * math.sqrt(small_photos / max(places, 1)))
            print(f"[photos] warning: too many photos: {small_photos} photos need a tile, but there are only {places} tiles "
                  f"away from the faces. Up to {small_photos - places} photos will be missing, the last ones in the "
                  f"order. To fit all, use about --tiles-across {across}, or fewer photos.")
        return covered

    def add_unused_photos(self):
        """
        Every unused photo takes the cell where the color gets worse the least.

        Never a cell on a face, and never the only use of another photo. If there
        are not more photos than cells away from the faces, there always is such a
        cell: otherwise each of those cells would have a different photo already.
        It is shown with its first crop, the whole photo with its faces. A close crop of
        a sleeve may have a better color, but nobody would recognise the photo.
        An unused photo is nowhere else, so it cannot repeat near itself.
        """
        if self.photo_order is None:
            return []
        uses = np.zeros(len(self.photos), dtype=int)
        for photo in [self.photo_of[tile] for tile in self.tile_at.values()] + [large.photo for large in self.large_photos]:
            uses[photo] += 1
        starred = {photo for photo, _ in self.starred}
        unused = [photo for photo in self.photo_order if not uses[photo]]
        unused.sort(key=lambda photo: photo not in starred)  # starred ones that found no large place go first

        cells = sorted(cell for cell in self.tile_at if len(cell) == 2 and not self._on_face[cell[1], cell[0]])
        if not unused or not cells:
            return []
        photo_of = np.array(self.photo_of)
        tile_colors = rgb_to_lab(np.array(self._tile_means))
        wanted = np.array([self._cell_colors[row, column] for column, row in cells])
        tiles = np.array([self.tile_at[cell] for cell in cells])
        error_now = np.linalg.norm(tile_colors[tiles] - wanted, axis=1)

        changed = []
        for photo in unused:
            whole_photo = self.photo_of.index(photo)
            errors = np.linalg.norm(tile_colors[whole_photo] - wanted, axis=1)
            harm = errors - error_now
            if self.soft_order:
                harm += self.soft_order.penalty(whole_photo, np.array([cell[0] for cell in cells]), errors.mean())
            harm[uses[photo_of[tiles]] < 2] = np.inf
            best = int(harm.argmin())
            if harm[best] == np.inf:
                break  # more photos than cells
            uses[photo_of[tiles[best]]] -= 1
            uses[photo] += 1
            tiles[best] = self.tile_at[cells[best]] = whole_photo
            changed.append(cells[best])
        print(f"[photos] {len(changed)} photos that matched no cell best were added where they change the colors least")
        return changed

    def draw_again(self, region_image, position):
        """The tile that is now at this position."""
        return self._draw(self.tile_at[position], region_image)

    def draw_large_photos(self, output):
        rows, columns = self._on_face.shape
        for large in self.large_photos:
            left, top, right, bottom = large.box(output.width / columns, output.height / rows)
            picture = large.picture
            if picture.size != (right - left, bottom - top):
                picture = picture.resize((right - left, bottom - top), Image.LANCZOS)
            output.paste(picture, (left, top))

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

    @property
    def grid_size(self):
        """(columns, rows) of the mosaic that was made."""
        rows, columns = self._on_face.shape
        return columns, rows

    def tile_grid(self):
        """
        The tile number in every cell, as a 2-D array. If some cells are cut
        into quarters, it has one number for every quarter of a cell. Cells under
        a large photo have no tile: -1.
        """
        columns, rows = (1 + max(position[i] for position in self.tile_at) for i in (0, 1))
        size = 2 if any(len(position) == 3 for position in self.tile_at) else 1
        grid = np.full((size * rows, size * columns), -1)
        for (x, y, *part), tile in self.tile_at.items():
            if part:
                grid[2 * y + part[0] // 2, 2 * x + part[0] % 2] = tile
            else:
                grid[size * y:size * (y + 1), size * x:size * (x + 1)] = tile
        return grid

    def photo_grid(self):
        """The same, but with photo numbers: all crops of one photo count as that photo."""
        tiles = self.tile_grid()
        photos = np.array(self.photo_of)[tiles]
        size = 1 + max(len(position) == 3 for position in self.tile_at)
        for large in self.large_photos:
            for x, y in large.cells():
                photos[size * y:size * (y + 1), size * x:size * (x + 1)] = large.photo
        return photos

    def photo_counts(self):
        """(file name, times used) for every photo, most used first. Unused photos have 0."""
        used = Counter(self.photo_of[tile] for tile in self.tile_at.values())
        used.update(large.photo for large in self.large_photos)
        return sorted(((name, used[i]) for i, name in enumerate(self.photos)), key=lambda pair: -pair[1])

    def _draw(self, idx, region_image):
        tile = self.tiles[idx]
        if self.color_shift == 0:
            return tile
        shift = self.color_shift * (mean_color(region_image) - self._tile_means[idx])
        shifted = np.asarray(tile, dtype=np.float64) + shift
        return Image.fromarray(np.clip(np.rint(shifted), 0, 255).astype(np.uint8))
