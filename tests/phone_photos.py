"""
Makes the kinds of files phones really produce, by converting one ordinary
photo. Used by test_photos.py.

If examples/test_photos/ has been downloaded, a real photo is converted.
Otherwise a simple drawn picture is used, so the tests work without it.
"""

import io
import os
import struct

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageDraw

from mosaica.examples.fetch_codebook_images import TEST_PHOTOS_DIR

# How a phone stores the pixels for each orientation note. Undoing this step
# is what "apply the note" means. 1 is upright; 6 is a phone held upright.
STORED_AS = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def upright_photo():
    """A 480 x 320 photo that looks different from every side."""
    if os.path.isdir(TEST_PHOTOS_DIR):
        for name in sorted(os.listdir(TEST_PHOTOS_DIR)):
            if name.endswith(".jpg"):
                photo = Image.open(os.path.join(TEST_PHOTOS_DIR, name)).convert("RGB")
                if photo.width > photo.height:
                    return photo.resize((480, 320))

    photo = Image.linear_gradient("L").resize((480, 320)).convert("RGB")
    draw = ImageDraw.Draw(photo)
    draw.rectangle((20, 20, 200, 120), fill=(200, 60, 40))
    draw.ellipse((300, 180, 440, 300), fill=(40, 160, 70))
    return photo


def orientation_note(number):
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = number
    return exif.tobytes()


def stored_sideways(photo, number):
    """The pixels as a phone would store them under this orientation note."""
    return photo if STORED_AS[number] is None else photo.transpose(STORED_AS[number])


def save_rotated_jpeg(photo, path, number):
    stored_sideways(photo, number).save(path, quality=95, exif=orientation_note(number))


def save_rotated_heic(photo, path, number, profile=None):
    """Given a note, pillow-heif also writes the HEIC kind of rotation, like an iPhone does."""
    options = {"icc_profile": profile} if profile else {}
    stored_sideways(photo, number).save(path, format="HEIF", quality=90, exif=orientation_note(number), **options)


def display_p3_profile():
    """
    The "Display P3" color profile that iPhones put in their photos, built by
    hand: a small table of contents followed by the numbers themselves.
    """
    def fixed(*numbers):  # ICC files store fractions as whole numbers of 1/65536
        return b"".join(struct.pack(">i", round(n * 65536)) for n in numbers)

    def text(words):
        data = words.encode("utf-16-be")
        return b"mluc" + bytes(4) + struct.pack(">II2s2sII", 1, 12, b"en", b"US", len(data), 28) + data

    curve = b"para" + bytes(4) + struct.pack(">HH", 3, 0) + fixed(2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)
    parts = {
        b"desc": text("Display P3"),
        b"cprt": text("Public domain"),
        b"wtpt": b"XYZ " + bytes(4) + fixed(0.9642, 1.0, 0.8249),
        b"rXYZ": b"XYZ " + bytes(4) + fixed(0.51512, 0.24120, -0.00105),
        b"gXYZ": b"XYZ " + bytes(4) + fixed(0.29198, 0.69225, 0.04189),
        b"bXYZ": b"XYZ " + bytes(4) + fixed(0.15710, 0.06657, 0.78407),
        b"rTRC": curve, b"gTRC": curve, b"bTRC": curve,
    }
    contents, data = struct.pack(">I", len(parts)), b""
    for name, part in parts.items():
        contents += struct.pack(">4sII", name, 128 + 4 + 12 * len(parts) + len(data), len(part))
        data += part + bytes(-len(part) % 4)

    header = struct.pack(">I4sI4s4s4s", 128 + len(contents) + len(data), b"", 0x04000000, b"mntr", b"RGB ", b"XYZ ")
    header += bytes(12) + b"acsp" + bytes(28) + fixed(0.9642, 1.0, 0.8249)
    return header.ljust(128, b"\0") + contents + data


def to_display_p3(photo):
    """The same colors written as Display P3 numbers, plus the profile to save with them."""
    profile = display_p3_profile()
    p3 = ImageCms.ImageCmsProfile(io.BytesIO(profile))
    return ImageCms.profileToProfile(photo, ImageCms.createProfile("sRGB"), p3, outputMode="RGB"), profile


def difference(image_a, image_b):
    """Average difference per color value, 0 to 255. Saving as JPEG alone costs about 1 or 2."""
    assert image_a.size == image_b.size, (image_a.size, image_b.size)
    return float(np.abs(np.asarray(image_a, dtype=float) - np.asarray(image_b, dtype=float)).mean())
