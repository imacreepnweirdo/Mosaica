"""
Check the fixed family photo lists. Needs no downloaded photos.

    python -m mosaica.tests.test_family_targets
"""

import os
import tempfile
from unittest.mock import patch

from mosaica.analysis import family_targets, targets


def test_lists():
    chosen = list(family_targets.FAMILY_TARGETS.values())
    customer = family_targets.CUSTOMER_PHOTOS
    assert len(chosen) == len(set(chosen)) == 8
    assert len(customer) == len(set(customer)) == 50
    assert not set(chosen) & set(customer), "a target must not be one of its own tiles"
    print("test_lists: OK")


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
    with tempfile.TemporaryDirectory() as folder:
        test_target_is_left_out(folder)
    print("\nAll family target tests passed.")
