"""
AvoidanceStrategy implementations: how to pick one tile from several ranked
candidate matches.
"""

from collections import deque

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
        column, row = position
        rng = np.random.default_rng([self.seed, column, row])
        return nearly_as_good[rng.integers(len(nearly_as_good))]


def _pick_allowed(picker, tile_ids, distances, position, banned):
    """Drop the banned tiles, then let the picker choose. None if nothing is left."""
    allowed = [i for i, tile in enumerate(tile_ids) if tile not in banned]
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
    Skip any candidate used within the last `window` picks; fall back to the
    best match if every candidate in the ranked list is on cooldown.

    Only looks back along the current row, so it cannot stop a tile from
    landing directly below itself. NeighborhoodAvoidance can.
    """

    def __init__(self, window=6, picker=None):
        self.window = window
        self.picker = picker or TilePicker()
        self.reset()

    @property
    def max_banned(self):
        return self.window

    def reset(self):
        self._recent = deque(maxlen=self.window)

    def choose(self, ranked_candidate_ids, distances=None, position=None):
        chosen = _pick_allowed(self.picker, ranked_candidate_ids, distances, position, self._recent)
        if chosen is None:
            chosen = ranked_candidate_ids[0]
        self._recent.append(chosen)
        return chosen


class NeighborhoodAvoidance(AvoidanceStrategy):
    """
    Skip any candidate already placed within `radius` cells, in any
    direction, including the rows above.

    Cells are filled left to right, top to bottom, so with radius 2 the cells
    already placed around the current one (X) are the ones marked #:

        # # # # #
        # # # # #
        # # X . .
    """

    def __init__(self, radius=2, picker=None):
        self.radius = radius
        self.picker = picker or TilePicker()
        self.reset()

    @property
    def max_banned(self):
        """The most tiles that can be banned at once (12 for radius 2)."""
        return self.radius * (2 * self.radius + 1) + self.radius

    def reset(self):
        self._placed = {}      # (column, row) -> tile
        self._last_used = {}   # tile -> how many cells were filled when it was last placed

    def choose(self, ranked_candidate_ids, distances=None, position=None):
        if position is None:
            raise ValueError("NeighborhoodAvoidance needs the cell's grid position")
        column, row = position

        nearby = [(column + dx, row + dy)
                  for dy in range(-self.radius, 1)
                  for dx in range(-self.radius, self.radius + 1)]
        banned = {self._placed[cell] for cell in nearby if cell in self._placed}

        chosen = _pick_allowed(self.picker, ranked_candidate_ids, distances, position, banned)
        if chosen is None:
            # Only possible with a very small codebook: reuse the tile that
            # was placed longest ago.
            chosen = min(ranked_candidate_ids, key=lambda tile: self._last_used[tile])

        self._last_used[chosen] = len(self._placed)
        self._placed[position] = chosen
        return chosen


def build_avoidance(avoid_repeat_within=6, avoid_radius=0, variety=0.0, seed=0):
    """
    avoid_radius > 0: ban tiles placed within that many cells in any direction.
    Otherwise avoid_repeat_within > 0: ban the last N tiles placed.

    Returns (avoidance, lookahead_k). lookahead_k is how many candidate tiles
    the matcher must rank; it has to be larger than the number of tiles that
    can be banned at once, or there might be none left to choose.
    """
    spare_candidates = 8
    picker = TilePicker(variety, seed)

    if avoid_radius > 0:
        avoidance = NeighborhoodAvoidance(avoid_radius, picker)
        return avoidance, avoidance.max_banned + spare_candidates
    if avoid_repeat_within > 0:
        avoidance = CooldownAvoidance(avoid_repeat_within, picker)
        # Without variety, one more than the banned tiles is always enough.
        extra = spare_candidates if variety > 0 else 1
        return avoidance, max(spare_candidates, avoidance.max_banned + extra)
    return NoAvoidance(picker), spare_candidates
