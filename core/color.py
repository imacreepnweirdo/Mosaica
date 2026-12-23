"""
RGB -> Lab color conversion.

RGB distances do not match what people see: the same numeric step can look
large in one color and invisible in another. Lab was designed so that equal
distances look roughly equally different. L is lightness (0-100), a runs from
green to red, b from blue to yellow. A distance of about 2 is just
noticeable, and 10 is clearly a different color.
"""

import numpy as np

# How much X, Y and Z (a device-independent color space) each of linear
# red, green and blue contributes. Standard sRGB values.
_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_WHITE = np.array([0.95047, 1.0, 1.08883])  # XYZ of pure white (D65 daylight)


def rgb_to_lab(rgb):
    """rgb: array of shape (..., 3) with values 0-255 -> same shape in Lab."""
    rgb = np.asarray(rgb, dtype=np.float64) / 255.0

    # Undo the brightness curve that image files are stored with.
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    xyz = linear @ _RGB_TO_XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    x, y, z = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def color_difference(rgb_a, rgb_b):
    """Distance in Lab between matching pixels of two RGB arrays."""
    return np.linalg.norm(rgb_to_lab(rgb_a) - rgb_to_lab(rgb_b), axis=-1)
