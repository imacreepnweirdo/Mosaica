"""
Numbers that describe how good a mosaic is.

  color_near / color_far   color error in Lab after a small / large blur.
                           Blurring imitates looking from further away, where
                           separate tiles melt together. Lower is better.
  structure                SSIM on blurred greyscale: are the shapes and edges
                           still there? 1 is identical, 0 is unrelated.
  detail                   the same score with hardly any blur: do the patterns
                           INSIDE each tile line up with the target? This is
                           what texture matching could improve, and structure
                           cannot see it. Always low for a mosaic.
  repeat_above             % of cells with the same tile directly above.
  repeat_near              % of cells whose tile was already placed within
                           2 cells (left, or in the two rows above).
  repeat_pattern           how regular the repeats are: the % of cells with the
                           same photo at one fixed distance, for the distance
                           where that happens most. In a plain area a high
                           value is seen as rows or stripes, even when no
                           repeat is near.
  tile_change              how far the drawn tiles' colors were moved from the
                           original photos, in Lab. 0 means untouched.

Those blur by a number of CELLS, so a finer grid is also judged with a finer
blur, and two grids cannot be compared. width_scores() and face_scores() are
for that: they blur by a fixed part of the picture or the face, like looking
at the same print from the same spot, however many tiles it has.

  wide_near / wide_far     color error, blurred by 1/200 and 1/50 of the width.
  wide_structure           SSIM, blurred by 1/200 of the width.
  face structure           SSIM inside one face, blurred by 1/20 of the FACE's
                           width, so small and large faces compare fairly.

Never judge on color error alone: recoloring the tiles lowers it almost
automatically, but the tiles stop being your real photos. tile_change is
there to show that cost.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from mosaica.core.color import color_difference

# Blur strength measured in cells, so it means the same for any cell size.
NEAR_BLUR_CELLS = 0.5
FAR_BLUR_CELLS = 2.0
DETAIL_BLUR_CELLS = 0.125

# Blur strength as a part of the picture's width, the same for every grid.
NEAR_BLUR_WIDTH = 1 / 200
FAR_BLUR_WIDTH = 1 / 50
FACE_BLUR_WIDTH = 1 / 20  # a part of the face's width

GREY = np.array([0.299, 0.587, 0.114])  # how bright red, green and blue look


def blur(rgb, sigma):
    """Blur the picture, but do not mix the three color channels together."""
    return gaussian_filter(rgb.astype(np.float64), sigma=(sigma, sigma, 0), mode="nearest")


def ssim(a, b, sigma):
    """
    Structural similarity of two greyscale images. Around every pixel it
    compares brightness, contrast and pattern inside a soft window of size
    `sigma`, then averages the result over the image.
    """
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2  # avoid dividing by ~0
    mean_a, mean_b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
    var_a = gaussian_filter(a * a, sigma) - mean_a ** 2
    var_b = gaussian_filter(b * b, sigma) - mean_b ** 2
    covariance = gaussian_filter(a * b, sigma) - mean_a * mean_b

    score = ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)
             / ((mean_a ** 2 + mean_b ** 2 + c1) * (var_a + var_b + c2)))
    return float(score.mean())


def picture_scores(target, mosaic, cell_size):
    """target, mosaic: RGB arrays of the same size. Returns the color and structure scores."""
    near_target, near_mosaic = blur(target, NEAR_BLUR_CELLS * cell_size), blur(mosaic, NEAR_BLUR_CELLS * cell_size)
    far_target, far_mosaic = blur(target, FAR_BLUR_CELLS * cell_size), blur(mosaic, FAR_BLUR_CELLS * cell_size)

    fine_target, fine_mosaic = blur(target, DETAIL_BLUR_CELLS * cell_size), blur(mosaic, DETAIL_BLUR_CELLS * cell_size)

    grey = np.array([0.299, 0.587, 0.114])
    return {
        "color_near": float(color_difference(near_target, near_mosaic).mean()),
        "color_far": float(color_difference(far_target, far_mosaic).mean()),
        "structure": ssim(near_target @ grey, near_mosaic @ grey, NEAR_BLUR_CELLS * cell_size),
        "detail": ssim(fine_target @ grey, fine_mosaic @ grey, 1.5 * DETAIL_BLUR_CELLS * cell_size),
    }


def width_scores(target, mosaic):
    """target, mosaic: RGB arrays of the same size. Comparable between different grids."""
    near, far = NEAR_BLUR_WIDTH * target.shape[1], FAR_BLUR_WIDTH * target.shape[1]
    near_target, near_mosaic = blur(target, near), blur(mosaic, near)
    # Neighboring pixels of a blurred picture are nearly equal, so comparing the
    # colors of every second one gives the same average in a quarter of the time.
    far_target, far_mosaic = blur(target, far), blur(mosaic, far)
    return {
        "wide_near": float(color_difference(near_target[::2, ::2], near_mosaic[::2, ::2]).mean()),
        "wide_far": float(color_difference(far_target[::2, ::2], far_mosaic[::2, ::2]).mean()),
        "wide_structure": ssim(near_target @ GREY, near_mosaic @ GREY, near),
    }


def face_structure(target, mosaic, box):
    """
    box: (left, top, right, bottom) of the face, as parts of the picture, 0 to 1.
    Only pixels inside the box are used.
    """
    height, width = target.shape[:2]
    left, top, right, bottom = (round(part * size) for part, size in zip(box, (width, height, width, height)))
    sigma = FACE_BLUR_WIDTH * (right - left)
    a, b = (gaussian_filter(picture[top:bottom, left:right] @ GREY, sigma, mode="nearest")
            for picture in (target, mosaic))
    return ssim(a, b, sigma)


def repeat_scores(tile_grid, radius=2):
    """tile_grid: 2-D array of tile numbers, one per cell."""
    rows, columns = tile_grid.shape
    above = tile_grid[1:] == tile_grid[:-1]

    near = 0
    for y in range(rows):
        for x in range(columns):
            left, right = max(0, x - radius), x + radius + 1
            rows_above = tile_grid[max(0, y - radius):y, left:right]
            same_row = tile_grid[y, left:x]
            if (rows_above == tile_grid[y, x]).any() or (same_row == tile_grid[y, x]).any():
                near += 1

    return {
        "repeat_above": 100 * float(above.mean()) if rows > 1 else 0.0,
        "repeat_near": 100 * near / tile_grid.size,
    }


def repeat_pattern(tile_grid, reach=10):
    """
    tile_grid: as above. Looks at every distance up to `reach` cells across and
    down, and returns the largest share of cells, in %, that are followed by
    the same tile at that distance.
    """
    rows, columns = tile_grid.shape
    most = 0.0
    for down in range(min(reach, rows - 1) + 1):
        for across in range(-min(reach, columns - 1), min(reach, columns - 1) + 1):
            if down == 0 and across <= 0:
                continue  # the same pairs of cells as with (-across, 0)
            here = tile_grid[:rows - down, max(0, -across):columns - max(0, across)]
            there = tile_grid[down:, max(0, across):columns + min(0, across)]
            most = max(most, 100 * float((here == there).mean()))
    return {"repeat_pattern": most}


def tile_change(mosaic, original_mosaic):
    """
    mosaic: the finished picture. original_mosaic: the same tiles in the same
    places, with their colors untouched.
    """
    return {"tile_change": float(color_difference(mosaic, original_mosaic).mean())}
