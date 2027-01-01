"""
Optional: early photos tend to go to the left of the mosaic, late ones to the right.

A tile that is far from its place in the order seems to match worse than it
does. It is a push, not a rule: a much better color still wins.
"""

import numpy as np


class SoftOrder:
    def __init__(self, strength, photo_order, photo_of):
        """
        strength: 0 = no effect. With 1, a photo at the wrong end of the mosaic counts as
            much worse as an average tile's whole distance from the cell.
        photo_order: photo numbers, first one first. photo_of: tile number -> photo number.
        """
        self.strength = strength
        self.columns = 1  # how many tiles the mosaic is wide; the renderer fills it in
        place_of_photo = np.zeros(len(photo_order))
        place_of_photo[photo_order] = np.linspace(0, 1, len(photo_order)) if len(photo_order) > 1 else 0.5
        self.places = place_of_photo[np.array(photo_of)]  # of every tile: 0 = far left, 1 = far right

    def penalty(self, tiles, columns, typical_distance):
        """All three can be arrays. Distances from the matchers have different scales, so it uses a typical one."""
        across = columns / max(self.columns - 1, 1)
        return self.strength * typical_distance * np.abs(self.places[tiles] - across)
