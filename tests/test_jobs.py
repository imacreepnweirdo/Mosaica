"""
Check the folders, limits, deletion and photo intake of the web page, without a browser or Flask.

    python -m mosaica.tests.test_jobs
"""

import io
import os
import tempfile
import threading
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaica.codebook.order import read_photo_list
from mosaica.core.photo import PhotoError
from mosaica.tests.phone_photos import save_rotated_heic, upright_photo
from mosaica.web import jobs, photos
from mosaica.web.jobs import JobStore, LimitError


def colorful_photo(seed, size):
    """Smooth like a real photo, so that it looks the same after resizing."""
    pixels = np.random.default_rng(seed).integers(0, 256, (4, 6, 3), dtype=np.uint8)
    return Image.fromarray(pixels).resize(size, Image.BICUBIC)


def put(job, picture, name, **options):
    """Adds a picture as if it was uploaded."""
    upload = job.path("upload.part")
    if callable(picture):
        picture(upload)
    else:
        picture.save(upload, options.pop("format", "JPEG"), **{"quality": 95, **options})
    return photos.add_photo(job, upload, name)


def dated(text):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9003] = text
    return exif


def names(job):
    return [photo["name"] for photo in job.data["photos"]]


def refused(error, function, *arguments):
    try:
        function(*arguments)
    except error as problem:
        return str(problem)
    raise AssertionError("should be refused")


def test_photos(store):
    job = store.create()
    assert put(job, colorful_photo(1, (300, 200)), "IMG 10.jpg") is None
    assert put(job, colorful_photo(2, (300, 200)), "IMG 2.jpg") is None
    assert put(job, colorful_photo(3, (300, 200)), "..\\..\\evil/../last.jpg", exif=dated("2020:01:01 10:00:00")) is None
    assert names(job) == ["last.jpg", "IMG 2.jpg", "IMG 10.jpg"], "by date, then by name"
    assert sorted(os.listdir(job.path("photos"))) == ["photo_001.jpg", "photo_002.jpg", "photo_003.jpg"]

    # Copies: a smaller one is skipped, a larger one takes the place, star included.
    photos.set_order(job, [{"number": n, "starred": n == 1} for n in (1, 3, 2)])
    assert names(job) == ["IMG 10.jpg", "last.jpg", "IMG 2.jpg"]
    small = colorful_photo(2, (300, 200)).resize((150, 100), Image.LANCZOS)
    assert put(job, small, "WhatsApp.jpg") == {"name": "WhatsApp.jpg", "reason": "the same picture as IMG 2.jpg"}
    big = colorful_photo(1, (300, 200)).resize((600, 400), Image.LANCZOS)
    assert put(job, big, "big.jpg") == {"name": "IMG 10.jpg", "reason": "the same picture as big.jpg, which is larger"}
    assert names(job) == ["big.jpg", "last.jpg", "IMG 2.jpg"] and job.data["photos"][0]["starred"]
    assert read_photo_list(job.path("photos.json")) == [
        ("photo_004.jpg", True), ("photo_003.jpg", False), ("photo_002.jpg", False)]

    # HEIC, turned upright, with a JPEG thumbnail. After sorting by hand, new photos come last.
    put(job, lambda path: save_rotated_heic(upright_photo(), path, 6), "iphone.heic")
    last = job.data["photos"][-1]
    assert last["file"] == "photo_005.heic" and (last["width"], last["height"]) == (480, 320)
    with Image.open(job.path("small", "photo_005.jpg")) as thumbnail:
        assert thumbnail.format == "JPEG" and thumbnail.size == (260, 173)

    # Problems, in plain words
    for picture, words in ((Image.new("RGB", (80, 300)), "too small"), (lambda path: open(path, "wb").close(), "damaged"),
                           (lambda path: Image.new("RGB", (200, 200)).save(path, "GIF"), "not a kind of picture")):
        assert words in refused(PhotoError, put, job, picture, "x")
    with patch.object(photos, "MAX_PIXELS", 1000):
        assert "too large" in refused(PhotoError, put, job, colorful_photo(9, (300, 200)), "x")

    # Wrong lists change nothing
    for wrong in ([], None, [{"number": 2}], [{"number": n, "starred": False} for n in (2, 2, 3, 4)],
                  [{"number": n, "starred": "yes"} for n in (2, 3, 4, 5)]):
        assert not photos.set_order(job, wrong)
    photos.sort_by_date(job)
    assert names(job)[0] == "last.jpg"

    # Removing a photo removes everything made from it
    open(job.path("cache", "codebook_x.pkl"), "wb").close()
    before = len(os.listdir(job.path("cache")))
    assert photos.remove_photo(job, 5) and not photos.remove_photo(job, 5)
    assert not any("005" in name for folder in ("photos", "small") for name in os.listdir(job.path(folder)))
    assert len(os.listdir(job.path("cache"))) <= before - 1 and not os.path.exists(job.path("cache", "codebook_x.pkl"))

    # The main photo, and another one in its place
    for number, format in ((7, "JPEG"), (8, "PNG")):
        colorful_photo(number, (400, 300)).save(job.path("upload.part"), format)
        photos.set_main(job, job.path("upload.part"), "me.x")
    assert job.data["main"]["file"] == "main.png" and not os.path.exists(job.path("main.jpg"))
    print("test_photos: OK")
    return job


def test_receive(store):
    job = store.create()
    photos.receive(io.BytesIO(b"abc"), job.path("a.part"), 3, job)
    assert "not complete" in refused(PhotoError, photos.receive, io.BytesIO(b"abc"), job.path("b.part"), 5, job)
    with patch.object(photos, "MAX_FILE_MB", 0):
        refused(PhotoError, photos.receive, io.BytesIO(b"abc"), job.path("c.part"), 3, job)
    job.deleted = True
    refused(PhotoError, photos.receive, io.BytesIO(b"abc"), job.path("d.part"), 3, job)
    job.deleted = False
    store.delete(job)
    print("test_receive: OK")


def test_limits(store):
    job = store.create()
    key = store.reserve(job, 1000, True)
    with patch.object(jobs, "MAX_PHOTOS", 1):
        assert "already 1 photos" in refused(LimitError, store.reserve, job, 1, True), "counts what is on its way"
        store.reserve(job, 1, False)  # the main photo is not one of them
    assert "over 50 MB" in refused(LimitError, store.reserve, job, 51 * jobs.MB, True)
    for name, words in (("MAX_JOB_MB", "one mosaic"), ("MAX_TOTAL_MB", "Delete an older one")):
        with patch.object(jobs, name, 0):
            assert words in refused(LimitError, store.reserve, job, 1, True)
    with patch.object(jobs, "KEEP_FREE_MB", 10 ** 9):
        assert "almost full" in refused(LimitError, store.reserve, job, 1, True)
    with patch.object(jobs, "MAX_JOBS", 1):
        assert "Delete one first" in refused(LimitError, store.create)
    del job.incoming[key]
    store.delete(job)
    print("test_limits: OK")


def test_deleting(store, used):
    """By the customer, by time, after a restart and after a crash. Other folders are never touched."""
    other = os.path.join(store.folder, "holiday photos")
    os.makedirs(other)
    with open(os.path.join(other, "job.json"), "w"):
        pass
    os.utime(os.path.join(other, "job.json"), (0, 0))

    again = JobStore(store.folder, 1).get(used.id)
    assert again.data == used.data, "a job survives a restart"
    for wrong in ("../holiday photos", "", "x" * 32, used.id.upper() + "\n", used.id + "/../x"):
        assert store.get(wrong) is None

    # An open file, such as a download, delays deletion on Windows, and clean() finishes it.
    with open(used.path("photos.json")), patch.object(jobs.time, "sleep"):
        gone = jobs.remove_folder(used.folder, 0.1)
    assert gone or not os.path.exists(used.path("job.json"))
    assert store.delete(used) and not os.path.exists(used.folder) and store.get(used.id) is None

    fresh, old, busy, crashed = (store.create() for _ in range(4))
    now = time.time()
    for job in (old, busy):
        os.utime(job.path("job.json"), (now - 3700, now - 3700))
    busy.incoming["x"] = (1, True)
    os.remove(crashed.path("job.json"))
    store.clean()
    assert not os.path.exists(old.folder) and store.get(old.id) is None
    assert all(os.path.exists(job.folder) for job in (fresh, busy, crashed)), "a new folder gets a minute"
    os.utime(crashed.folder, (now - 61, now - 61))
    JobStore(store.folder, 1).clean()  # a new start knows none of them
    assert not os.path.exists(crashed.folder) and not os.path.exists(busy.folder) and os.path.exists(fresh.folder)
    store.delete(fresh)
    assert os.listdir(store.folder) == ["holiday photos"] and os.listdir(other) == ["job.json"]

    # In the background
    quick = JobStore(store.folder, 1.5 / 3600)
    quick.keep_cleaning()
    job = quick.create()
    time.sleep(4)
    assert not os.path.exists(job.folder)
    print("test_deleting: OK")


def test_deleting_during_upload(store):
    """Nothing may come back after a job is deleted."""
    job = store.create()
    started = threading.Event()

    def upload():
        with job.lock:
            started.set()
            time.sleep(0.5)
            put(job, colorful_photo(1, (300, 200)), "a.jpg")

    thread = threading.Thread(target=upload)
    thread.start()
    started.wait()
    assert store.delete(job)
    thread.join()
    assert not os.path.exists(job.folder)
    print("test_deleting_during_upload: OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        store = JobStore(os.path.join(folder, "jobs"), 1)
        used = test_photos(store)
        test_receive(store)
        test_limits(store)
        test_deleting_during_upload(store)
        test_deleting(store, used)
    print("\nAll job tests passed.")
