"""
Turns a folder of photos into a list of tile-sized PIL Images ("the codebook"),
with disk caching so repeated runs on the same folder are instant.

Photos that cannot be used (damaged, very small, or an exact copy of another
one) are skipped and listed in plain language; the rest are used as normal.
"""

import hashlib
import io
import os

from PIL import Image

from mosaica.codebook import scanner, cache
from mosaica.core.photo import PhotoError, open_photo

MIN_PHOTO_SIDE = 100  # pixels; anything smaller is an icon or a preview, not a photo


def _resize_cover(image, width, height):
    """
    Resize + center-crop to exactly (width, height), preserving aspect ratio
    (like CSS 'object-fit: cover') instead of squishing the source image.
    """

    src_ratio = image.width / image.height
    dst_ratio = width / height

    if src_ratio > dst_ratio:
        new_height = height
        new_width = max(width, int(height * src_ratio))
    else:
        new_width = width
        new_height = max(height, int(width / src_ratio))
    # max(): int() rounds down, and for a 9 x 14 tile 8.9999 became 8. The tile
    # was then one pixel too narrow, and the gap was left black.

    resized = image.resize((new_width, new_height), Image.LANCZOS)

    left = (new_width - width) // 2
    top = (new_height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _to_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _make_tiles(paths, tile_width, tile_height):
    """Returns (tiles, problems): one tile per usable photo, one sentence per skipped photo."""
    tiles, problems = [], []
    first_with = {}  # fingerprint of a file's contents -> name of the first file that had them

    for path in paths:
        name = os.path.basename(path)
        with open(path, "rb") as f:
            fingerprint = hashlib.sha1(f.read()).hexdigest()
        if fingerprint in first_with:
            problems.append(f"{name}: an exact copy of {first_with[fingerprint]}")
            continue
        first_with[fingerprint] = name

        try:
            photo = open_photo(path)
        except PhotoError as error:
            problems.append(f"{name}: {error}")
            continue
        if min(photo.size) < MIN_PHOTO_SIDE:
            problems.append(f"{name}: too small to look good ({photo.width} x {photo.height} pixels; "
                            f"each side needs at least {MIN_PHOTO_SIDE})")
            continue
        tiles.append(_resize_cover(photo, tile_width, tile_height))

    return tiles, problems


def _print_report(used, problems):
    print(f"[codebook] usable photos: {used}, skipped: {len(problems)}")
    for problem in problems:
        print(f"  - {problem}")


def load_codebook(codebook_dir, tile_width, tile_height, cache_dir="cache", use_cache=True, report=True):
    """
    Returns a list of PIL Images, one per usable photo in codebook_dir, each
    resized to (tile_width, tile_height).

    report: say how many photos can be used, and why any others were skipped.
    """

    signature = scanner.folder_signature(codebook_dir)
    cache_key = f"codebook_{signature}_{tile_width}x{tile_height}"

    if use_cache:
        cached = cache.load(cache_dir, cache_key)
        if cached is not None:
            if report:
                _print_report(len(cached["tiles"]), cached["problems"])
            return [Image.open(io.BytesIO(b)) for b in cached["tiles"]]

    paths = scanner.find_images(codebook_dir)
    if not paths:
        raise ValueError(f"No photos found in {codebook_dir}")

    tiles, problems = _make_tiles(paths, tile_width, tile_height)
    if report:
        _print_report(len(tiles), problems)
    if not tiles:
        raise ValueError(f"None of the {len(paths)} photos in {codebook_dir} can be used")

    if use_cache:
        cache.save(cache_dir, cache_key, {"tiles": [_to_bytes(t) for t in tiles], "problems": problems})

    return tiles
