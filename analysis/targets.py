"""
The fixed set of test photos used for every measurement in this project.

Using the same photos every time is what makes "before" and "after" numbers
comparable. Each photo is also left OUT of its own codebook: otherwise the
matcher could tile a picture with a small copy of itself, which would make
the results look better than they are.
"""

import os
import shutil

from PIL import Image

from mosaica.core.photo import open_photo

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHOTOS_DIR = os.path.join(PROJECT_DIR, "examples", "photos")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")  # git-ignored
CACHE_DIR = os.path.join(RESULTS_DIR, "cache")

# short name -> file name in examples/photos
TARGETS = {
    "tree_road": "pexels_16767121.jpg",  # big smooth sky plus a detailed tree
    "lake": "pexels_36135026.jpg",       # strong blues, sharp horizontal edge
    "aerial": "pexels_30490416.jpg",     # teal water, dense green trees
    "trees_up": "pexels_7844128.jpg",    # high contrast, very textured
    "robin": "pexels_32162192.jpg",      # one clear subject, blurry background
    "whale": "pexels_20339651.jpg",      # greyscale
    "sunset": "pexels_13248795.jpg",     # smooth gradient over a dark foreground
    "flowers": "pexels_7359304.jpg",     # one saturated color, few similar tiles
}


MAX_TARGET_SIDE = 650  # most of the photos are already this size


def target_path(name):
    """
    Path of the target, shrunk so its longest side is at most 650 px.

    The CNN is slow on a laptop CPU, and this keeps every target near 1,000
    cells. It also stops the bigger photos from dominating the averages.
    """
    folder = os.path.join(RESULTS_DIR, "targets")
    path = os.path.join(folder, f"{name}.png")
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        image = open_photo(os.path.join(PHOTOS_DIR, TARGETS[name]))
        image.thumbnail((MAX_TARGET_SIDE, MAX_TARGET_SIDE), Image.LANCZOS)
        image.save(path)
    return path


def codebook_without(name):
    """Return a folder holding every photo except target `name`."""
    wanted = [file_name for file_name in os.listdir(PHOTOS_DIR) if file_name != TARGETS[name]]
    return link_photos(PHOTOS_DIR, wanted, f"without_{name}")


def link_photos(source_dir, file_names, folder_name):
    """
    Make results/codebooks/<folder_name> hold exactly these photos.

    The files are hardlinks (a second name for the same data on disk), so
    these folders take almost no space.
    """
    folder = os.path.join(RESULTS_DIR, "codebooks", folder_name)
    os.makedirs(folder, exist_ok=True)

    for file_name in set(os.listdir(folder)) - set(file_names):
        os.remove(os.path.join(folder, file_name))  # left over from an older list; the original stays

    for file_name in file_names:
        source, destination = os.path.join(source_dir, file_name), os.path.join(folder, file_name)
        if os.path.exists(destination):
            continue
        try:
            os.link(source, destination)
        except OSError:  # e.g. a drive that does not support hardlinks
            shutil.copy2(source, destination)

    return folder
