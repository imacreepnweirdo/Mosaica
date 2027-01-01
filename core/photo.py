"""
The one place where photos are opened.

A photo file is more than its pixels. Phones often save a picture sideways
together with a note saying "turn me before showing" (the EXIF orientation),
and many use a wider range of colors than normal screens, described by an
embedded color profile. Ignore the first and the picture is sideways; ignore
the second and its colors look dull. Everything else in mosaica can rely on
getting an upright picture with ordinary sRGB colors from open_photo().
"""

import io
import re
from datetime import datetime

from PIL import ExifTags, Image, ImageCms, ImageOps
from pillow_heif import register_heif_opener

# Teaches Pillow to read HEIC/HEIF, the format iPhones save by default. Those
# files are turned upright by pillow-heif itself, which also clears the note,
# so they are not turned a second time below.
register_heif_opener()

# Raise this number whenever open_photo() starts returning different pixels, or
# codebook/loader.py starts accepting different photos. It is part of every
# cache name, so old cached tiles are then left unused.
PHOTO_LOADING_VERSION = 7

_SRGB = ImageCms.createProfile("sRGB")


class PhotoError(ValueError):
    """A photo that cannot be used. The message is written for the customer."""


def _open(source, formats):
    """Read only the start of the file: format, size and notes, but no pixels yet."""
    try:
        return Image.open(source, formats=formats)
    except FileNotFoundError:
        raise PhotoError("the file could not be found")
    except Image.DecompressionBombError:
        raise PhotoError("the picture is far too large")
    except Exception:  # a damaged file can go wrong in many different ways
        raise PhotoError("it is damaged, or not a kind of picture we can read")


def photo_size(source, formats=None):
    """(width, height) of a photo the right way up. Fast: does not read the pixels."""
    image = _open(source, formats)
    width, height = image.size
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation)
    except Exception:
        orientation = None  # unreadable notes: open_photo() will not turn it either
    if isinstance(source, str):
        image.close()
    # Notes 5 to 8 mean a quarter turn, which swaps width and height.
    return (height, width) if orientation in (5, 6, 7, 8) else (width, height)


def capture_date(path):
    """When a photo was taken, from the notes in its file. None if they do not say."""
    try:
        with Image.open(path) as image:
            notes = image.getexif().get_ifd(ExifTags.IFD.Exif)
        text = notes.get(ExifTags.Base.DateTimeOriginal) or notes.get(ExifTags.Base.DateTimeDigitized)
        return datetime(*[int(number) for number in re.findall(r"\d+", text)[:6]])  # "2024:05:31 18:20:00"
    except Exception:
        return None  # no notes, damaged ones, or a camera that did not know the date: "0000:00:00"


def open_photo(source, formats=None):
    """
    Open a photo the right way up, in ordinary sRGB colors, as an RGB image.

    source: a file path, or an open file (the web page's upload).
    formats: allowed file formats, e.g. ["JPEG", "PNG"]. None allows all.
    Raises PhotoError, with a message in plain language, if it cannot be read.
    """
    image = _open(source, formats)
    try:
        image.load()
    except Exception:
        raise PhotoError("it is damaged: part of the picture is missing")
    return _to_srgb(_turn_upright(image))


def _turn_upright(image):
    try:
        return ImageOps.exif_transpose(image)
    except Exception:
        return image  # damaged notes are no reason to refuse a good picture


def _to_srgb(image):
    """Convert to RGB, using the embedded color profile if there is a usable one."""
    profile_bytes = image.info.get("icc_profile")
    if profile_bytes:
        if image.mode not in ("RGB", "L", "CMYK"):  # the kinds of pixels profiles describe
            image = image.convert("RGB")
        try:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(profile_bytes))
            if "sRGB" not in ImageCms.getProfileDescription(profile):  # else nothing to do
                return ImageCms.profileToProfile(image, profile, _SRGB, outputMode="RGB")
        except (ImageCms.PyCMSError, OSError):
            pass  # a broken profile: use the colors as they are
    return image.convert("RGB")
