"""
Check the fixed family photo lists. Needs no downloaded photos.

    python -m mosaica.tests.test_family_targets
"""

import dataclasses
import json
import os
import tempfile
from unittest.mock import patch

from PIL import Image

from mosaica.analysis import family_eval, family_pictures, family_targets, targets


def test_lists():
    chosen = list(family_targets.FAMILY_TARGETS.values())
    customer = family_targets.CUSTOMER_PHOTOS
    assert len(chosen) == len(set(chosen)) == 8
    assert len(customer) == len(set(customer)) == 50
    assert not set(chosen) & set(customer), "a target must not be one of its own tiles"
    print("test_lists: OK")


def test_face_boxes():
    """Every target has its faces marked, as sensible parts of the picture."""
    assert set(family_eval.FACE_BOXES) == set(family_targets.FAMILY_TARGETS)
    boxes = [box for faces in family_eval.FACE_BOXES.values() for box in faces.values()]
    assert len(boxes) == 20
    for left, top, right, bottom in boxes:
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1
    print("test_face_boxes: OK")


def test_settings_are_fair():
    """No setting twice, and every overlay is also measured without the overlay."""
    settings = family_eval.all_settings()
    assert len(set(settings)) == len({str(setting) for setting in settings}) == len(settings)
    for setting in settings:
        assert dataclasses.replace(setting, overlay=0) in settings, setting
    print("test_settings_are_fair: OK")


def test_table(folder):
    """Averages over the targets, under the right heading even if scores were saved in another order."""
    first, second = family_eval.Setting(), family_eval.Setting(crops=7)
    for target, extra in (("baby", 0), ("old_man", 2)):
        scores = {str(first): {"scores": {"wide_near": 10 + extra, "photos_used": 40}},
                  str(second): {"scores": {"photos_used": 50, "wide_near": 5}}}
        with open(os.path.join(folder, f"{target}.json"), "w") as f:
            json.dump(scores, f)
    with patch.object(family_eval, "SCORES_DIR", folder):
        lines = family_eval.write_table([first, second, family_eval.Setting(across=80)]).splitlines()
    assert lines[0] == "| setting | wide_near | photos_used |"
    assert lines[2:] == [f"| {first} | 11.0 | 40.0 |", f"| {second} | 5.0 | 50.0 |"], lines
    print("test_table: OK")


def test_comparison_picture():
    """Small faces get a finer grid, and every column has the same height so the rows line up."""
    assert family_pictures.grid_for_faces({"near": (0, 0, 0.5, 1), "far": (0.6, 0, 0.7, 1)}) == 150
    for name, boxes in family_eval.FACE_BOXES.items():
        *_, (title, last) = family_pictures.columns_for(name).items()
        smallest = min(right - left for left, _, right, _ in boxes.values())
        assert smallest * last.across >= family_pictures.FACE_TILES, name

    photo = Image.new("RGB", (400, 300))
    assert family_pictures.cut_face(photo, (0.5, 0.5, 0.7, 0.7)).size == (120, 90)  # 1.5 x the face
    boxes = {"one": (0.1, 0.1, 0.3, 0.4), "two": (0.5, 0.1, 0.7, 0.4), "three": (0.7, 0.5, 0.9, 0.8)}
    heights = {family_pictures.draw_column("title", family_eval.Setting(), picture, 60, boxes, photo).height
               for picture in (photo, Image.new("RGB", (960, 704)), Image.new("RGB", (960, 736)))}
    assert len(heights) == 1, heights
    print("test_comparison_picture: OK")


def test_target_is_left_out(folder):
    """Even if a target were on the customer's list, it would not become a tile."""
    photos = os.path.join(folder, "photos")
    os.makedirs(photos)
    for number in (1, 2, 3):
        with open(os.path.join(photos, f"pexels_{number}.jpg"), "w") as f:
            f.write(str(number))

    with patch.object(family_targets, "TEST_PHOTOS_DIR", photos), patch.object(targets, "RESULTS_DIR", folder), \
            patch.object(family_targets, "FAMILY_TARGETS", {"a": 2}), \
            patch.object(family_targets, "CUSTOMER_PHOTOS", [1, 2, 3]):
        for make_folder in (family_targets.customer_folder, family_targets.all_photos_folder):
            assert sorted(os.listdir(make_folder("a"))) == ["pexels_1.jpg", "pexels_3.jpg"]

        # A photo taken off the list disappears from the folder, but is not deleted.
        with patch.object(family_targets, "CUSTOMER_PHOTOS", [3]):
            assert os.listdir(family_targets.customer_folder("a")) == ["pexels_3.jpg"]
        assert len(os.listdir(photos)) == 3
    print("test_target_is_left_out: OK")


if __name__ == "__main__":
    test_lists()
    test_face_boxes()
    test_settings_are_fair()
    test_comparison_picture()
    for test in (test_table, test_target_is_left_out):
        with tempfile.TemporaryDirectory() as folder:
            test(folder)
    print("\nAll family target tests passed.")
