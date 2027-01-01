"""
Check that saved-again photos count as one photo, and different shots do not.

    python -m mosaica.tests.test_copies
"""

import contextlib
import io
import os
import shutil
import tempfile

from PIL import Image

from mosaica.analysis.family_targets import photo_path
from mosaica.codebook.copies import is_same_photo, tiny_picture
from mosaica.codebook.loader import load_codebook
from mosaica.codebook.order import order_photos
from mosaica.core.photo import open_photo
from mosaica.examples.fetch_codebook_images import FAMILY_SETS
from mosaica.tests.drawn_faces import picture_with_faces


def whatsapp_copy(photo, longest_side=800, quality=60):
    small = photo.copy()
    small.thumbnail((longest_side, longest_side))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=quality)
    return open_photo(buffer)


def same(a, b):
    return is_same_photo(a.size, tiny_picture(a), b.size, tiny_picture(b))


def test_loader_keeps_the_largest(folder):
    shot = picture_with_faces((1200, 900), [(240, 200, 240)])
    next_shot = picture_with_faces((1200, 900), [(260, 200, 240)])  # the person moved a little
    whatsapp_copy(shot).save(os.path.join(folder, "a copy.jpg"))
    shot.save(os.path.join(folder, "b original.png"))
    whatsapp_copy(shot, 500).save(os.path.join(folder, "c copy.jpg"))
    shutil.copy(os.path.join(folder, "a copy.jpg"), os.path.join(folder, "d exact.jpg"))
    next_shot.save(os.path.join(folder, "e next.png"))

    with contextlib.redirect_stdout(io.StringIO()) as printed:
        codebook = load_codebook(folder, 16, 16, use_cache=False, crops=2)
    assert codebook.photos == ["b original.png", "e next.png"], codebook.photos
    assert codebook.copies == dict.fromkeys(["a copy.jpg", "c copy.jpg", "d exact.jpg"], "b original.png")
    assert "a copy.jpg: the same picture as b original.png, which is larger" in printed.getvalue()
    assert set(codebook.photo_of) == {0, 1}

    # A list that stars the copy means the photo that is used.
    path = os.path.join(folder, "list.json")
    with open(path, "w") as f:
        f.write('[{"file": "e next.png"}, {"file": "c copy.jpg", "starred": true}]')
    assert order_photos(codebook.photos, codebook.dates, path, codebook.copies)[:2] == ([1, 0], [0])
    print("test_loader_keeps_the_largest: OK")


def test_plain_photos():
    """Two skies with a slightly different blue are two photos."""
    def sky(blue):
        ramp = Image.linear_gradient("L").resize((600, 400)).point(lambda value: 120 + value // 4)
        return Image.merge("RGB", (ramp, ramp, Image.new("L", ramp.size, blue)))

    assert same(sky(220), whatsapp_copy(sky(220))) and not same(sky(220), sky(190))
    print("test_plain_photos: OK")


def test_same_family_sets():
    """Different shots of the same people stay separate, and a copy of each is recognised."""
    for title, numbers in FAMILY_SETS.items():
        if not all(os.path.exists(photo_path(number)) for number in numbers):
            print(f"SKIPPED {title}: the test photos are not downloaded")
            continue
        photos = []
        for number in numbers:
            photo = open_photo(photo_path(number))
            assert same(photo, whatsapp_copy(photo)), number
            photos.append((photo.size, tiny_picture(photo)))
            # A second shot with the camera moved by 1% would look like this.
            moved = photo.crop((photo.width // 100, 0, photo.width, photo.height)).resize(photo.size, Image.BICUBIC)
            assert not same(photo, moved), f"{number}: a moved camera was taken for a copy"
        for i, a in enumerate(photos):
            assert not any(is_same_photo(*a, *b) for b in photos[i + 1:]), title
    print("test_same_family_sets: OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        test_loader_keeps_the_largest(folder)
    test_plain_photos()
    test_same_family_sets()
    print("\nAll copy tests passed.")
