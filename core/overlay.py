"""
Blends a little of the original photo over the finished mosaic.

Tiles can only show one color per cell, so eyes and mouths get lost. A faint
copy of the photo on top brings them back. The price: every tile is tinted
with a bit of the photo, so the tiles are less like the customer's pictures.
"""

from PIL import Image

MAX_OVERLAY = 0.3  # above this it looks like a photo with a texture, not a mosaic
STRIP_HEIGHT = 256


def add_overlay(mosaic, photo, amount, covered=None):
    """
    Changes `mosaic` in place.

    amount: 0 leaves the mosaic alone, 0.3 mixes in 30% of the photo.
    covered: the (left, top, right, bottom) part of the photo that the mosaic
        shows. Default: all of it.
    """
    if not 0 <= amount <= MAX_OVERLAY:
        raise ValueError(f"the overlay must be between 0 and {MAX_OVERLAY}")
    if amount == 0:
        return

    photo = photo.resize(mosaic.size, Image.LANCZOS, box=covered)
    # One strip at a time, so a third copy of a huge picture is never needed.
    for top in range(0, mosaic.height, STRIP_HEIGHT):
        strip = (0, top, mosaic.width, min(top + STRIP_HEIGHT, mosaic.height))
        mosaic.paste(Image.blend(mosaic.crop(strip), photo.crop(strip), amount), strip)
