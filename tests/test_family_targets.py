"""
Check the fixed family photo lists. Needs no downloaded photos.

    python -m mosaica.tests.test_family_targets
"""

import dataclasses
import json
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from mosaica.analysis import family_eval, family_pictures, family_targets, targets
from mosaica.faces import grid_plan
from mosaica.faces.detector import Face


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


def test_setting_names():
    """The names are the keys of the saved scores, so the old ones must stay the same."""
    defaults = "shift 0.45, overlay 0.2, random order, face-safe crops"
    for setting, name in [(family_eval.Setting(across=None), "crops 1, grid from photo size, shift 0.3, overlay 0"),
                          (family_eval.Setting(7, 80, 0.6, 0.2), "crops 7, 80 across, shift 0.6, overlay 0.2"),
                          (family_eval.HUNDRED, f"crops 7, 100 across, {defaults}"),
                          (family_eval.AUTO, f"crops 7, grid from faces, {defaults}, small tiles on faces")]:
        assert str(setting) == name
    print("test_setting_names: OK")


def test_auto_grid(folder):
    """With the grid from the faces, the tiles are drawn at the size that fits the chosen number."""
    photo = os.path.join(folder, "photo.png")
    Image.new("RGB", (400, 300)).save(photo)
    with patch.object(family_eval, "photo_path", return_value=photo), \
            patch.object(family_eval, "customer_folder", return_value=folder), \
            patch.object(family_eval, "build_renderer"), patch.object(family_eval, "run_config") as run_config, \
            patch.object(grid_plan, "faces_in_file", return_value=[Face(0.1, 0.1, 0.2, 0.3)]):
        for setting, across, small_areas in ((family_eval.HUNDRED, 100, 0), (family_eval.AUTO, 120, 1)):
            family_eval.make_mosaic("baby", setting)
            config = run_config.call_args.args[0]
            assert (config.tiles_across, len(config.small_tile_areas)) == (across, small_areas)
            assert config.output_tile_width == family_eval.DRAWN_WIDTH // across
    print("test_auto_grid: OK")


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
        only_baby = family_eval.write_table([first], ["baby"]).splitlines()
    assert lines[0] == "| setting | wide_near | photos_used |"
    assert lines[2:] == [f"| {first} | 11.0 | 40.0 |", f"| {second} | 5.0 | 50.0 |"], lines
    assert only_baby[2:] == [f"| {first} | 10.0 | 40.0 |"], only_baby
    print("test_table: OK")


def test_comparison_picture():
    """Each target gets the right columns, faces are counted in tiles, and the rows of all columns line up."""
    for name in family_targets.FAMILY_TARGETS:
        photo, *mosaics = family_pictures.columns_for(name).values()
        assert photo is None and mosaics[:2] == [family_eval.HUNDRED, family_eval.AUTO]
        if name in family_eval.SMALL_FACES:
            assert set(mosaics) == set(family_eval.GRIDS_FOR_SMALL_FACES), "the same settings as in the table"
        else:
            assert len(mosaics) == 2

    photo = Image.new("RGB", (400, 300))
    assert family_pictures.cut_face(photo, (0.5, 0.5, 0.7, 0.7), margin=0.25).size == (120, 90)  # 1.5 x the face
    assert family_pictures.cut_piece(photo, (0.5, 0.5, 0.7, 0.7)).size == (48, 48)  # 12% of the width

    # 20 x 15 tiles; the one in the middle of the first face is cut into quarters.
    boxes = {"one": (0.1, 0.1, 0.3, 0.4), "two": (0.5, 0.1, 0.7, 0.4), "three": (0.7, 0.5, 0.9, 0.8)}
    tile_at = {(column, row): 0 for column in range(20) for row in range(15) if (column, row) != (4, 3)}
    renderer = SimpleNamespace(tile_at={**tile_at, **{(4, 3, part): 0 for part in range(4)}})
    assert family_pictures.face_in_tiles(boxes["one"], renderer) == "8 small tiles"
    assert family_pictures.face_in_tiles(boxes["two"], renderer) == "4 tiles"

    with patch.dict(family_pictures.FACE_BOXES, {"test": boxes}):
        heights = {family_pictures.draw_column("photo", None, photo, "test").height}
        for height in (704, 736):  # half a tile lower and higher than the photo's shape
            made = Image.new("RGB", (960, height)), renderer
            with patch.object(family_pictures, "make_mosaic", return_value=made):
                heights.add(family_pictures.draw_column("auto", family_eval.AUTO, photo, "test").height)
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
    test_setting_names()
    test_comparison_picture()
    for test in (test_auto_grid, test_table, test_target_is_left_out):
        with tempfile.TemporaryDirectory() as folder:
            test(folder)
    print("\nAll family target tests passed.")
