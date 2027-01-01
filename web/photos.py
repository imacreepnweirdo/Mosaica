"""
Takes uploaded photos into a job: checks them, makes the thumbnails, recognises
copies, and keeps the order and the stars.

Photos are opened one at a time, because one from a modern phone takes up to
200 MB of memory when it is unpacked.
"""

import os
import threading
from datetime import datetime

import numpy as np
from PIL import Image

from mosaica.codebook.copies import is_same_photo, tiny_picture
from mosaica.codebook.loader import MIN_PHOTO_SIDE
from mosaica.codebook.order import order_photos
from mosaica.core.photo import PhotoError, capture_date, open_photo, photo_size
from mosaica.faces.detector import faces_in_file, faces_key
from mosaica.web.jobs import MAX_FILE_MB, MB

# HEIF includes the .heic files iPhones make. MPO is a JPEG with a second picture in it.
ENDINGS = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "HEIF": ".heic"}
FORMATS = ["JPEG", "PNG", "WEBP", "BMP", "HEIF"]
MAX_PIXELS = 60_000_000  # a small file can unpack into a gigantic picture
THUMBNAIL = 260  # pixels, the longest side

one_at_a_time = threading.Lock()


def shown_name(name):
    """A file name from the browser, made safe to show."""
    name = name.replace("\\", "/").split("/")[-1]
    return "".join(letter for letter in name if letter.isprintable())[:120] or "photo"


def receive(stream, path, expected, job):
    """Writes an upload to a file in small pieces, so that it never is in memory as a whole."""
    received = 0
    with open(path, "xb") as f:
        while piece := stream.read(256 * 1024):
            received += len(piece)
            if received > MAX_FILE_MB * MB or job.deleted:
                raise PhotoError("the upload was stopped")
            f.write(piece)
    if received != expected:
        raise PhotoError("the upload was not complete. Try this photo again")


def _check(path):
    """Opens a photo after checking what it is. Returns (picture, file ending)."""
    width, height = photo_size(path, FORMATS)  # reads only the start of the file
    if width * height > MAX_PIXELS:
        raise PhotoError(f"the picture is too large ({width} x {height} pixels; the limit is "
                         f"{MAX_PIXELS // 1_000_000} million pixels)")
    if min(width, height) < MIN_PHOTO_SIDE:
        raise PhotoError(f"too small to look good ({width} x {height} pixels; each side needs at least "
                         f"{MIN_PHOTO_SIDE})")
    with Image.open(path, formats=FORMATS) as image:
        ending = ENDINGS[image.format]
    return open_photo(path, FORMATS), ending


def _save_thumbnail(picture, path):
    small = picture.copy() if max(picture.size) <= THUMBNAIL else picture.resize(
        [max(1, round(side * THUMBNAIL / max(picture.size))) for side in picture.size], Image.LANCZOS, reducing_gap=3)
    small.save(path, "JPEG", quality=85)


def set_main(job, upload, name):
    """upload: path of the received file, in the job's folder. Raises PhotoError if it cannot be used."""
    with one_at_a_time:
        picture, ending = _check(upload)
        _save_thumbnail(picture, job.path("small", "main.jpg"))
        old = job.data["main"]
        if old:
            _forget_faces(job, job.path(old["file"]))
            os.remove(job.path(old["file"]))
        os.replace(upload, job.path("main" + ending))
        faces_in_file(job.path("main" + ending), job.path("cache"), picture)
    job.data["main"] = {"file": "main" + ending, "name": shown_name(name), "width": picture.width,
                        "height": picture.height, "version": job.data["version"]}
    job.changed()


def add_photo(job, upload, name):
    """Adds a tile photo. Returns what was skipped, as {"name", "reason"}, or None. Raises PhotoError."""
    name, photos = shown_name(name), job.data["photos"]
    with one_at_a_time:
        picture, ending = _check(upload)
        tiny, size, date = tiny_picture(picture), picture.size, capture_date(upload)
        same = next((photo for photo in photos if is_same_photo(
            (photo["width"], photo["height"]), np.load(_small(job, photo, ".npy")), size, tiny)), None)
        if same and size[0] * size[1] <= same["width"] * same["height"]:
            if date and not same["date"]:  # WhatsApp removes the date, the original may have it
                same["date"] = date.isoformat()
                _sort(job)
            return {"name": name, "reason": f"the same picture as {same['name']}"}

        number = job.data["next_number"]
        photo = {"number": number, "file": f"photo_{number:03d}{ending}", "name": name, "starred": False,
                 "date": date.isoformat() if date else None, "width": size[0], "height": size[1]}
        _save_thumbnail(picture, _small(job, photo, ".jpg"))
        np.save(_small(job, photo, ".npy"), tiny)
        os.replace(upload, job.path("photos", photo["file"]))
        # Looking for faces takes half a second. Done here, the preview does not have to wait for it.
        faces_in_file(job.path("photos", photo["file"]), job.path("cache"), picture)

    job.data["next_number"] += 1
    if not same:
        photos.append(photo)
        forget_tiles(job)  # they are kept for a whole set of photos, and this is a new set
        _sort(job)
        return None
    # This one is larger, so it takes the place of the other one.
    photo["starred"], photo["date"] = same["starred"], photo["date"] or same["date"]
    photos[photos.index(same)] = photo
    _delete_files(job, same)
    _sort(job)
    return {"name": same["name"], "reason": f"the same picture as {name}, which is larger"}


def remove_photo(job, number):
    photo = next((photo for photo in job.data["photos"] if photo["number"] == number), None)
    if photo:
        job.data["photos"].remove(photo)
        _delete_files(job, photo)
        job.changed()
    return photo is not None


def set_order(job, wanted):
    """wanted: [{"number": 3, "starred": true}, ...] with exactly the photos of this job. False if it is not."""
    photos = {photo["number"]: photo for photo in job.data["photos"]}
    try:
        numbers = [entry["number"] for entry in wanted]
        stars = [entry["starred"] for entry in wanted]
        if sorted(numbers) != sorted(photos) or not all(isinstance(star, bool) for star in stars):
            return False
    except (TypeError, KeyError):
        return False
    if numbers != [photo["number"] for photo in job.data["photos"]]:
        job.data["sorted_by_hand"] = True
    for number, star in zip(numbers, stars):
        photos[number]["starred"] = star
    job.data["photos"] = [photos[number] for number in numbers]
    job.changed()
    return True


def sort_by_date(job):
    job.data["sorted_by_hand"] = False
    _sort(job)


def _sort(job):
    """By date, as the command line does, until the customer changes the order. New photos then come last."""
    photos = job.data["photos"]
    if not job.data["sorted_by_hand"]:
        dates = [photo["date"] and datetime.fromisoformat(photo["date"]) for photo in photos]
        order = order_photos([photo["name"] for photo in photos], dates).photos
        job.data["photos"] = [photos[i] for i in order]
    job.changed()


def _small(job, photo, ending):
    return job.path("small", os.path.splitext(photo["file"])[0] + ending)


def _forget_faces(job, path):
    key = job.path("cache", faces_key(path) + ".pkl")
    if os.path.exists(key):
        os.remove(key)


def _delete_files(job, photo):
    """The photo and everything made from it. Cached tiles of all photos are in one file, so all of them go."""
    original = job.path("photos", photo["file"])
    _forget_faces(job, original)
    for path in (original, _small(job, photo, ".jpg"), _small(job, photo, ".npy")):
        os.remove(path)
    forget_tiles(job)


def forget_tiles(job):
    for name in os.listdir(job.path("cache")):
        if not name.startswith("faces_"):
            os.remove(job.path("cache", name))
