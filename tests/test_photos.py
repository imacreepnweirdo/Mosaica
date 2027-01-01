"""
Check that photos open correctly, whatever a phone did to them. No CNN weights needed.

    python -m mosaica.tests.test_photos
"""

import contextlib
import hashlib
import io
import os
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaica.codebook import cache, loader, scanner
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.photo import PhotoError, open_photo, photo_size
from mosaica.core.pipeline import plan_output_size, run_config, run_mosaic
from mosaica.tests.phone_photos import (STORED_AS, difference, display_p3_profile, save_rotated_heic,
                                        save_rotated_jpeg, to_display_p3, upright_photo)


def test_all_orientations(folder):
    photo = upright_photo()
    for number in STORED_AS:
        path = os.path.join(folder, f"note{number}.jpg")
        save_rotated_jpeg(photo, path, number)
        assert difference(open_photo(path), photo) < 5, f"orientation note {number}"
        assert photo_size(path) == photo.size, f"orientation note {number}"
    print("test_all_orientations: OK")


def test_planned_size_matches_result(folder):
    """The size is planned from the file header, before the photo is turned."""
    photo = upright_photo()
    for number in (1, 6):
        path = os.path.join(folder, f"note{number}.jpg")
        save_rotated_jpeg(photo, path, number)
        planned = plan_output_size(path, 16, 16)
        config = MosaicConfig(mode="color", target_path=path, output_path="unused")
        made = run_mosaic(path, os.path.join(folder, "out.png"), build_renderer(config), 16, 16)
        assert planned == made.size == (480, 320)
    print("test_planned_size_matches_result: OK")


def test_color_profile(folder):
    photo = upright_photo()
    p3_pixels, profile = to_display_p3(photo)
    path = os.path.join(folder, "iphone.jpg")
    p3_pixels.save(path, quality=95, icc_profile=profile)

    ignored = difference(Image.open(path).convert("RGB"), photo)
    used = difference(open_photo(path), photo)
    assert used < 3 and used < ignored, (used, ignored)

    # One pure color with a known answer: sRGB red is (234, 51, 35) in Display P3.
    Image.new("RGB", (64, 64), (234, 51, 35)).save(path, quality=100, icc_profile=profile)
    assert np.allclose(open_photo(path).getpixel((32, 32)), (255, 0, 0), atol=4)

    # A broken profile must not stop the photo from being used.
    photo.save(path, quality=95, icc_profile=b"nonsense")
    assert difference(open_photo(path), photo) < 5
    assert len(display_p3_profile()) % 4 == 0
    print("test_color_profile: OK")


def test_heic(folder):
    """HEIC files open upright for every rotation, and are found in a tile folder."""
    photo = upright_photo()
    for number in STORED_AS:
        path = os.path.join(folder, f"IMG_{number}.HEIC")
        save_rotated_heic(photo, path, number)
        assert difference(open_photo(path), photo) < 5, f"orientation note {number}"
        assert photo_size(path) == photo.size, f"orientation note {number}"

    p3_pixels, profile = to_display_p3(photo)
    save_rotated_heic(p3_pixels, os.path.join(folder, "iphone.heif"), 6, profile)
    assert difference(open_photo(os.path.join(folder, "iphone.heif")), photo) < 5

    tiles = loader.load_codebook(folder, 48, 32, use_cache=False).tiles
    assert len(tiles) == 1, "nine times the same photo"
    small = photo.resize((48, 32), Image.LANCZOS)
    assert all(difference(tile, small) < 5 for tile in tiles)
    print("test_heic: OK")


def test_unreadable_photo(folder):
    path = os.path.join(folder, "broken.jpg")
    upright_photo().save(path)
    with open(path, "rb") as f:
        whole = f.read()
    for content, words in [(whole[:len(whole) // 2], "part of the picture is missing"), (b"hello", "damaged, or not")]:
        with open(path, "wb") as f:
            f.write(content)
        try:
            open_photo(path)
        except PhotoError as error:
            assert words in str(error), error
        else:
            raise AssertionError("expected PhotoError")
    print("test_unreadable_photo: OK")


def test_old_cache_is_not_used(folder):
    """Tiles cached before the rotation fix are sideways and must be left alone."""
    photos, cache_dir = os.path.join(folder, "photos"), os.path.join(folder, "cache")
    os.makedirs(photos)
    path = os.path.join(photos, "phone.jpg")
    save_rotated_jpeg(upright_photo(), path, 6)

    # Exactly the name and contents the old version would have saved.
    stat = os.stat(path)
    old_signature = hashlib.sha1(f"phone.jpg:{stat.st_size}:{int(stat.st_mtime)}".encode()).hexdigest()
    sideways = loader._to_bytes(loader._resize_cover(Image.open(path).convert("RGB"), 48, 32))
    cache.save(cache_dir, f"codebook_{old_signature}_48x32", [sideways])  # the old version saved a plain list

    for run in ("new", "cached"):
        tile = loader.load_codebook(photos, 48, 32, cache_dir).tiles[0]
        assert difference(tile, upright_photo().resize((48, 32), Image.LANCZOS)) < 5, run

    # The embedding cache is named after the same signature, so it changes too.
    before = scanner.folder_signature(photos)
    with patch.object(scanner, "PHOTO_LOADING_VERSION", 999):
        assert scanner.folder_signature(photos) != before
    print("test_old_cache_is_not_used: OK")


def test_bad_photos_are_reported(folder):
    """One good photo among bad ones: the bad ones are explained, the good one is used."""
    photo = upright_photo()
    good = os.path.join(folder, "a_good.jpg")
    photo.save(good)
    shutil.copy(good, os.path.join(folder, "b_copy.jpg"))
    photo.resize((60, 40)).save(os.path.join(folder, "c_tiny.jpg"))
    with open(good, "rb") as f:
        whole = f.read()
    with open(os.path.join(folder, "d_cut_off.jpg"), "wb") as f:
        f.write(whole[:len(whole) // 2])
    with open(os.path.join(folder, "e_empty.heic"), "wb"):
        pass

    for run in ("first", "cached"):  # the cached run must repeat the report
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            tiles = loader.load_codebook(folder, 48, 32, os.path.join(folder, "cache"))
        said = said.getvalue()
        assert len(tiles) == 1, run
        for words in ("usable photos: 1, skipped: 4", "b_copy.jpg: an exact copy of a_good.jpg",
                      "c_tiny.jpg: too small to look good (60 x 40 pixels", "d_cut_off.jpg: it is damaged: part",
                      "e_empty.heic: it is damaged, or not a kind"):
            assert words in said, (run, words, said)

    os.remove(good)
    os.remove(os.path.join(folder, "b_copy.jpg"))
    try:
        loader.load_codebook(folder, 48, 32, use_cache=False)
    except ValueError as error:
        assert "None of the 3 photos" in str(error)
    else:
        raise AssertionError("expected ValueError")
    print("test_bad_photos_are_reported: OK")


def test_no_black_edges(folder):
    """A white photo must fill the whole tile, whatever the tile's shape."""
    for width, height in [(9, 14), (14, 9), (16, 16), (48, 33), (7, 31)]:
        photo = Image.new("RGB", (width * 20, height * 20), "white")
        tile = loader._resize_cover(photo, width, height)
        assert tile.size == (width, height)
        assert tile.getextrema() == ((255, 255),) * 3, (width, height)
    print("test_no_black_edges: OK")


def test_batch_size_with_phone_photos(folder):
    """Phone photos as tiles and as target, all default options: the result must not depend on --batch-size."""
    photos = os.path.join(folder, "photos")
    os.makedirs(photos)
    photo = upright_photo()
    for number in STORED_AS:
        tinted = Image.blend(photo, Image.new("RGB", photo.size, (30 * number, 100, 255 - 30 * number)), 0.5)
        save_rotated_jpeg(tinted, os.path.join(photos, f"{number}.jpg"), number)
    target = os.path.join(folder, "target.jpg")
    save_rotated_jpeg(photo, target, 6)

    config = MosaicConfig(mode="photo", target_path=target, output_path=os.path.join(folder, "out.png"),
                          codebook_dir=photos, cache_dir=os.path.join(folder, "cache"), tiles_across=20)
    pictures = [np.asarray(run_config(config, build_renderer(config), batch_size=size))
                for size in (1, 7, 128)]
    assert np.array_equal(pictures[0], pictures[1]) and np.array_equal(pictures[0], pictures[2])
    print("test_batch_size_with_phone_photos: OK")


TESTS = [test_all_orientations, test_planned_size_matches_result, test_color_profile, test_heic,
         test_unreadable_photo, test_old_cache_is_not_used, test_bad_photos_are_reported, test_no_black_edges,
         test_batch_size_with_phone_photos]

if __name__ == "__main__":
    for test in TESTS:
        with tempfile.TemporaryDirectory() as folder:
            test(folder)
    print("\nAll photo tests passed.")
