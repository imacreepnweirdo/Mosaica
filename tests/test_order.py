"""
Check the order of the photos: from a JSON list, from dates, or from names.

    python -m mosaica.tests.test_order
"""

import json
import os
import tempfile
from datetime import datetime

from PIL import ExifTags, Image

from mosaica.codebook.order import natural_key, order_photos
from mosaica.core.photo import capture_date


def test_without_a_list():
    assert sorted(["b.jpg", "IMG 10.jpg", "img 2.jpg", "3.jpg"], key=natural_key) == \
        ["3.jpg", "b.jpg", "img 2.jpg", "IMG 10.jpg"]
    names = ["10.jpg", "2.jpg", "new.jpg", "old.jpg"]
    order = order_photos(names, [None, None, datetime(2024, 1, 1), datetime(1999, 1, 1)])
    assert (order.photos, order.starred) == ([3, 2, 1, 0], [])
    assert "date they were taken, then the 2 without a date by file name" in order.messages[0]
    order = order_photos(names, [None] * 4)
    assert order.photos == [1, 0, 2, 3] and "file name" in order.messages[0]
    print("test_without_a_list: OK")


def test_dates(folder):
    def save(name, note):
        exif = Image.Exif()
        exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = note
        path = os.path.join(folder, name)
        Image.new("RGB", (20, 20)).save(path, exif=exif)
        return path

    for name in ("a.jpg", "a.heic"):
        assert capture_date(save(name, "2024:05:31 18:20:07")) == datetime(2024, 5, 31, 18, 20, 7), name
    assert capture_date(save("b.jpg", "0000:00:00 00:00:00")) is None
    Image.new("RGB", (20, 20)).save(os.path.join(folder, "c.png"))
    assert capture_date(os.path.join(folder, "c.png")) is None
    print("test_dates: OK")


def test_list(folder):
    path = os.path.join(folder, "photos.json")

    def order(entries):
        with open(path, "w", encoding="utf-8") as f:
            f.write(entries if isinstance(entries, str) else json.dumps(entries))
        return order_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg"], [None] * 4, path)

    made = order([{"file": "C.JPG", "starred": True}, {"file": "gone.jpg"}, {"file": "a.jpg"},
                  {"file": "b.jpg", "starred": True}])
    assert (made.photos, made.starred) == ([2, 0, 1, 3], [2, 1])
    assert "gone.jpg" in made.messages[1] and "1 photos are not in the list" in made.messages[2]

    for wrong, words in (("[{", "not a correct JSON file"), ("{}", "must be a list"), (["a.jpg"], "photo 1"),
                         ([{"file": "a.jpg", "starred": "no"}], "must look like")):
        try:
            order(wrong)
        except ValueError as error:
            assert words in str(error), error
        else:
            raise AssertionError(f"{wrong} should be refused")
    print("test_list: OK")


if __name__ == "__main__":
    test_without_a_list()
    with tempfile.TemporaryDirectory() as folder:
        test_dates(folder)
        test_list(folder)
    print("\nAll order tests passed.")
