"""
AvoidanceStrategy implementations: how to pick one tile from several ranked
candidate matches.
"""

from collections import Counter, deque

import numpy as np

from mosaica.matching.base import AvoidanceStrategy


class TilePicker:
    """
    Picks one tile from the candidates that are still allowed.

    variety = 0 always takes the best match. In a flat sky that means every
    cell wants the same few tiles in the same order, and the eye sees a grid
    pattern. With variety = 0.25, any tile whose distance is within 25% of
    the best one counts as "nearly as good", and one of those is picked at
    random.

    The random choice is seeded from (seed, cell position). So a cell always
    gets the same random numbers, however the cells are split into batches.
    """

    def __init__(self, variety=0.0, seed=0):
        self.variety = variety
        self.seed = seed

    def pick(self, tile_ids, distances, position):
        """tile_ids: allowed tiles, best first. distances: how far each one is from the cell."""
        if self.variety == 0 or len(tile_ids) == 1:
            return tile_ids[0]
        if distances is None or position is None:
            raise ValueError("variety needs each candidate's distance and the cell's grid position")

        limit = distances[0] * (1 + self.variety)
        nearly_as_good = [tile for tile, distance in zip(tile_ids, distances) if distance <= limit]
        rng = np.random.default_rng([self.seed, *position])
        return nearly_as_good[rng.integers(len(nearly_as_good))]


def _pick_allowed(picker, tile_ids, distances, position, photo, banned):
    """
    Drop every tile cut from a banned photo, then let the picker choose.
    photo: function that gives a tile's photo. Returns None if nothing is left.
    """
    allowed = [i for i, tile in enumerate(tile_ids) if photo(tile) not in banned]
    if not allowed:
        return None
    allowed_distances = None if distances is None else [distances[i] for i in allowed]
    return picker.pick([tile_ids[i] for i in allowed], allowed_distances, position)


class NoAvoidance(AvoidanceStrategy):
    """Never ban a tile. Simple, but repeats a lot on flat regions."""

    def __init__(self, picker=None):
        self.picker = picker or TilePicker()

    def choose(self, ranked_candidate_ids, distances=None, position=None):
        return self.picker.pick(ranked_candidate_ids, distances, position)


class CooldownAvoidance(AvoidanceStrategy):
    """
    Skip any photo used within the last `window` picks; fall back to the
    best match if every candidate in the ranked list is on cooldown.

    Only looks back along the current row, so it cannot stop a tile from
    landing directly below itself. NeighborhoodAvoidance can.
    """

    def __init__(self, window=6, picker=None, photo_of=None):
        self.window = window
        self.photo_of = photo_of
        self.picker = picker or TilePicker()
        self.reset()

    @property
    def max_banned(self):
        return self.window

    def reset(self):
        self._recent = deque(maxlen=self.window)

    def choose(self, ranked_candidate_ids, distances=None, position=None):
        chosen = _pick_allowed(self.picker, ranked_candidate_ids, distances, position, self.photo, self._recent)
        if chosen is None:
            chosen = ranked_candidate_ids[0]
        self._recent.append(self.photo(chosen))
        return chosen


def are_near(a, b, radius):
    """
    Are two tiles within `radius` tiles of each other, in any direction?

    a, b: positions, (column, row) or (column, row, part) for a quarter of a
    cell. If one of the two is a quarter, distances are counted in quarters.
    """
    if len(a) == len(b) == 2:
        return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= radius

    gaps = []
    for side in (0, 1):  # across, then down
        starts, ends = [], []
        for position in (a, b):
            start, size = 2 * position[side], 2  # a whole cell is two quarters wide
            if len(position) == 3:
                start, size = start + (position[2] % 2, position[2] // 2)[side], 1
            starts.append(start)
            ends.append(start + size)
        gaps.append(max(starts) - min(ends))  # how many quarters fit between the two; 0 if they touch
    return max(gaps) < radius


class NeighborhoodAvoidance(AvoidanceStrategy):
    """
    Skip any photo already placed within `radius` cells, in any
    direction, including the rows above.

    When cells are filled left to right, top to bottom, with radius 2 the
    cells already placed around the current one (X) are the ones marked #:

        # # # # #
        # # # # #
        # # X . .

    any_order: cells may be filled in any order, so all 24 cells around the
    current one may have been placed already.

    small_tiles: some cells are cut into quarters (see are_near).
    """

    def __init__(self, radius=2, picker=None, photo_of=None, any_order=False, small_tiles=False):
        self.radius = radius
        self.any_order = any_order
        self.small_tiles = small_tiles
        self.photo_of = photo_of
        self.picker = picker or TilePicker()
        self.reset()

    @property
    def max_banned(self):
        """
        The most photos that can be banned at once: 12 for radius 2, 24 in any
        order, and twice as many if the cells next to this one are quarters.
        """
        if self.any_order:
            most = (2 * self.radius + 1) ** 2 - 1
        else:
            most = self.radius * (2 * self.radius + 1) + self.radius
        return 2 * most if self.small_tiles else most

    def reset(self):
        self._placed = {}      # (column, row) -> list of (position, photo): one tile, or up to four quarters
        self._last_used = {}   # photo -> how many tiles had been placed when it was last used
        self._count = 0        # how many tiles have been placed

    def choose(self, ranked_candidate_ids, distances=None, position=None):
        if position is None:
            raise ValueError("NeighborhoodAvoidance needs the cell's grid position")
        column, row = position[:2]

        banned = set()
        for y in range(row - self.radius, row + self.radius + 1):
            for x in range(column - self.radius, column + self.radius + 1):
                for other, photo in self._placed.get((x, y), []):
                    if are_near(position, other, self.radius):
                        banned.add(photo)

        chosen = _pick_allowed(self.picker, ranked_candidate_ids, distances, position, self.photo, banned)
        if chosen is None:
            # Only possible with very few photos: reuse the one that was
            # placed longest ago.
            chosen = min(ranked_candidate_ids, key=lambda tile: self._last_used[self.photo(tile)])

        self.place(position, self.photo(chosen))
        return chosen

    def place(self, position, photo):
        self._last_used[photo] = self._count
        self._count += 1
        self._placed.setdefault(position[:2], []).append((position, photo))


def build_avoidance(avoid_repeat_within=6, avoid_radius=0, variety=0.0, seed=0, photo_of=None, any_order=False,
                    small_tiles=False):
    """
    avoid_radius > 0: ban photos placed within that many cells in any direction.
    Otherwise avoid_repeat_within > 0: ban the last N photos placed.
    photo_of: which photo each tile was cut from; None if each is its own photo.
    any_order: the cells will not be filled row by row.
    small_tiles: some cells will be cut into quarters.

    Returns (avoidance, lookahead_k). lookahead_k is how many candidate tiles
    the matcher must rank; it has to be larger than the number of tiles that
    can be banned at once, or there might be none left to choose. Banning one
    photo bans all its tiles, so 12 photos with 7 crops each can be 84 tiles.
    """
    spare_candidates = 8
    tiles_per_photo = max(Counter(photo_of).values()) if photo_of else 1
    picker = TilePicker(variety, seed)

    if any_order and avoid_radius == 0:
        raise ValueError("an avoid radius of 0 only works when cells are filled in rows (--fill-order rows)")
    if avoid_radius > 0:
        avoidance = NeighborhoodAvoidance(avoid_radius, picker, photo_of, any_order, small_tiles)
        return avoidance, avoidance.max_banned * tiles_per_photo + spare_candidates
    if avoid_repeat_within > 0:
        avoidance = CooldownAvoidance(avoid_repeat_within, picker, photo_of)
        # Without variety, one more than the banned tiles is always enough.
        extra = spare_candidates if variety > 0 else 1
        return avoidance, max(spare_candidates, avoidance.max_banned * tiles_per_photo + extra)
    return NoAvoidance(picker), spare_candidates
