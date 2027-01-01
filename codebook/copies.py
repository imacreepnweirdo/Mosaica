"""
Recognises copies of one photo.

WhatsApp and other apps save a photo again, smaller and with lower quality. The
file is then completely different, but the picture is the same. So photos are
compared as tiny pictures of 64 x 64 colors. Saving again hardly changes those.
Another shot of the same people changes some of them a lot, because somebody or
the camera always moves a little.
"""

import numpy as np
from PIL import Image

SIDE = 64
SHAPE_DIFFERENCE = 0.02  # resizing rounds to whole pixels, so width / height can change a little

# The biggest difference (0 to 255) allowed anywhere in the tiny picture, and on
# average. Measured on the test photos: copies of 480 pixels and more stay below 19
# and 3.1, and different photos are above 120 and 19. The limits are close to the
# copies, because a missed copy does little harm, but a wrongly merged photo is lost.
# The average keeps plain photos apart, such as two skies with a different blue.
MOST_DIFFERENCE = 20
MOST_ON_AVERAGE = 4


def tiny_picture(photo):
    return np.asarray(photo.resize((SIDE, SIDE), Image.BOX), dtype=np.int16)


def is_same_photo(size_a, tiny_a, size_b, tiny_b):
    """size: (width, height) of the photo. tiny: its tiny_picture()."""
    shape_a, shape_b = size_a[0] / size_a[1], size_b[0] / size_b[1]
    if abs(shape_a / shape_b - 1) > SHAPE_DIFFERENCE:
        return False
    difference = np.abs(tiny_a - tiny_b).mean(axis=2)
    return difference.max() <= MOST_DIFFERENCE and difference.mean() <= MOST_ON_AVERAGE
