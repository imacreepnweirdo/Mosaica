"""
Turns a folder of photos into a list of tile-sized PIL Images ("the codebook"),
with disk caching so repeated runs on the same folder are instant.

Photos that cannot be used (damaged, very small, or a copy of another one) are skipped and listed in plain language; the rest are used as normal.
"""

import hashlib
import io
import os
from dataclasses import dataclass, field

from PIL import Image

from mosaica.codebook import scanner, cache
from mosaica.codebook.copies import is_same_photo, tiny_picture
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
    copies: dict = field(default_factory=dict)  # file that was left out -> the file with the same picture that is used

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


@dataclass
class _Photo:
    """One usable photo while the codebook is being made."""

    name: str
    size: tuple
    tiny: object  # its tiny_picture(), to recognise copies
    date: object
    faces: list
    tiles: list
    copies: list = field(default_factory=list)  # names of files with the same picture that were left out


def _make_codebook(paths, tile_width, tile_height, crops, shape, use_faces, cache_dir):
    """Returns (codebook, problems), with one sentence in problems per skipped photo."""
    photos, problems = [], []
    first_with = {}  # fingerprint of a file's contents -> the photo that had them first

    for number, path in enumerate(paths, start=1):
        if number % 10 == 0:
            print(f"[codebook] reading photo {number} of {len(paths)}")
        name = os.path.basename(path)
        with open(path, "rb") as f:
            fingerprint = hashlib.sha1(f.read()).hexdigest()
        if fingerprint in first_with:
            first_with[fingerprint].copies.append(name)
            problems.append(f"{name}: an exact copy of {first_with[fingerprint].name}")
            continue

        try:
            picture = open_photo(path)
        except PhotoError as error:
            problems.append(f"{name}: {error}")
            continue
        if min(picture.size) < MIN_PHOTO_SIDE:
            problems.append(f"{name}: too small to look good ({picture.width} x {picture.height} pixels; "
                            f"each side needs at least {MIN_PHOTO_SIDE})")
            continue

        tiny, date = tiny_picture(picture), capture_date(path)
        same = next((photo for photo in photos if is_same_photo(photo.size, photo.tiny, picture.size, tiny)), None)
        if same:
            first_with[fingerprint] = same
            same.date = same.date or date  # WhatsApp removes the date, the original may have it
            if picture.width * picture.height <= same.size[0] * same.size[1]:
                same.copies.append(name)
                problems.append(f"{name}: the same picture as {same.name}")
                continue
            # This one is larger, so it takes the place of the other one.
            problems.append(f"{same.name}: the same picture as {name}, which is larger")
            same.copies.append(same.name)

        faces = faces_in_file(path, cache_dir, picture) if use_faces else []
        tiles = [_resize_cover(crop, tile_width, tile_height)
                 for crop in make_crops(picture, crops, MIN_PHOTO_SIDE, shape, faces)]
        if same:
            same.name, same.size, same.tiny, same.faces, same.tiles = name, picture.size, tiny, faces, tiles
        else:
            photos.append(_Photo(name, picture.size, tiny, date, faces, tiles))
            first_with[fingerprint] = photos[-1]

    codebook = Codebook(
        tiles=[tile for photo in photos for tile in photo.tiles],
        photo_of=[number for number, photo in enumerate(photos) for _ in photo.tiles],
        photos=[photo.name for photo in photos],
        face_count=sum(len(photo.faces) for photo in photos),
        dates=[photo.date for photo in photos],
        copies={copy: photo.name for photo in photos for copy in photo.copies})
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
                                cached["dates"], cached["copies"])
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
                                          "face_count": codebook.face_count, "dates": codebook.dates,
                                          "copies": codebook.copies, "problems": problems})

    return codebook
