"""
Turns a folder of photos into a list of tile-sized PIL Images ("the codebook"),
with disk caching so repeated runs on the same folder are instant.

Photos that cannot be used (damaged, very small, or an exact copy of another
one) are skipped and listed in plain language; the rest are used as normal.
"""

import hashlib
import io
import os
from dataclasses import dataclass, field

from PIL import Image

from mosaica.codebook import scanner, cache
from mosaica.codebook.crops import crops_key, make_crops
from mosaica.core.photo import PhotoError, capture_date, open_photo
from mosaica.faces.detector import can_find_faces, faces_in_file

MIN_PHOTO_SIDE = 100  # pixels; anything smaller is an icon or a preview, not a photo


@dataclass
class Codebook:
    """The tiles, and which photo each one was cut from."""

    tiles: list  # tile-sized pictures
    photo_of: list  # photo_of[tile number] = photo number
    photos: list  # photos[photo number] = file name
    face_count: int = 0  # how many faces were found in the photos
    dates: list = field(default_factory=list)  # dates[photo number] = when it was taken, or None

    def __len__(self):
        return len(self.tiles)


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


def _make_codebook(paths, tile_width, tile_height, crops, shape, use_faces, cache_dir):
    """Returns (codebook, problems), with one sentence in problems per skipped photo."""
    codebook, problems = Codebook([], [], []), []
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

        codebook.photos.append(name)
        codebook.dates.append(capture_date(path))
        faces = faces_in_file(path, cache_dir, photo) if use_faces else []
        codebook.face_count += len(faces)
        for crop in make_crops(photo, crops, MIN_PHOTO_SIDE, shape, faces):
            codebook.tiles.append(_resize_cover(crop, tile_width, tile_height))
            codebook.photo_of.append(len(codebook.photos) - 1)

    return codebook, problems


def _print_report(codebook, problems):
    print(f"[codebook] usable photos: {len(codebook.photos)}, skipped: {len(problems)}")
    if len(codebook.tiles) > len(codebook.photos):
        print(f"[codebook] {len(codebook.tiles)} tiles cut from them"
              + (f", around the {codebook.face_count} faces in them" if codebook.face_count else ""))
    for problem in problems:
        print(f"  - {problem}")


def load_codebook(codebook_dir, tile_width, tile_height, cache_dir="cache", use_cache=True, report=True, crops=1,
                  use_faces=False, shape=None):
    """
    Returns a Codebook with tiles of (tile_width, tile_height) pixels.

    crops: the most tiles to cut from one photo. 1 uses each photo whole.

    report: say how many photos can be used, and why any others were skipped.

    use_faces: find the faces first, and do not cut through them.

    shape: width / height of a cell. Tiles made for drawing can be a pixel off
        from that, and must still be cut from the same places as the tiles
        made for matching. Default: the shape of the tile itself.
    """

    shape = shape or tile_width / tile_height
    use_faces = use_faces and can_find_faces()
    signature = scanner.folder_signature(codebook_dir)
    cache_key = f"codebook_{signature}_{tile_width}x{tile_height}_{crops_key(crops, shape, use_faces)}"

    if use_cache:
        cached = cache.load(cache_dir, cache_key)
        if cached is not None:
            tiles = [Image.open(io.BytesIO(b)) for b in cached["tiles"]]
            codebook = Codebook(tiles, cached["photo_of"], cached["photos"], cached["face_count"],
                                cached["dates"])
            if report:
                _print_report(codebook, cached["problems"])
            return codebook

    paths = scanner.find_images(codebook_dir)
    if not paths:
        raise ValueError(f"No photos found in {codebook_dir}")

    codebook, problems = _make_codebook(paths, tile_width, tile_height, crops, shape, use_faces,
                                        cache_dir if use_cache else None)
    if report:
        _print_report(codebook, problems)
    if not codebook.tiles:
        raise ValueError(f"None of the {len(paths)} photos in {codebook_dir} can be used")

    if use_cache:
        cache.save(cache_dir, cache_key, {"tiles": [_to_bytes(tile) for tile in codebook.tiles],
                                          "photo_of": codebook.photo_of, "photos": codebook.photos,
                                          "face_count": codebook.face_count, "dates": codebook.dates, "problems": problems})

    return codebook
