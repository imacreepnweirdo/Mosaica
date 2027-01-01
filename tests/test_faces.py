"""
Check the face detection. Uses drawn faces, and no internet.

    python -m mosaica.tests.test_faces

The test with the real model is skipped if the model has not been downloaded.
"""

import contextlib
import hashlib
import importlib.util
import io
import os
import tempfile
from unittest.mock import patch

from mosaica.analysis.face_check import compare
from mosaica.faces import detector, fetch_model
from mosaica.faces.detector import Face, can_find_faces, faces_in_file, find_faces, shared_part
from mosaica.tests.drawn_faces import picture_with_faces


def test_finds_drawn_faces():
    """Big and small faces, three skin tones, landscape and portrait pictures; and no faces where there are none."""
    if not can_find_faces():
        print("test_finds_drawn_faces: SKIPPED")
        return
    light, brown, dark = (224, 178, 148), (150, 100, 70), (95, 62, 45)
    for size, drawn in [((1600, 1000), [(60, 40, 700, light), (900, 100, 60, brown), (1200, 300, 90, dark)]),
                        ((1000, 1600), [(30, 30, 800, dark), (200, 1200, 70, light)]),
                        ((300, 200), [(100, 30, 90, brown)])]:
        found = find_faces(picture_with_faces(size, drawn))
        assert len(found) == len(drawn), (size, found)
        assert found == sorted(found, key=lambda face: -face.width), "widest first"
        for left, top, width, _ in drawn:
            true = Face(left / size[0], top / size[1], (left + width) / size[0], (top + 1.3 * width) / size[1])
            best = max(found, key=lambda face: shared_part(face, true))
            # The drawing includes hair around the face, so the box must be a bit narrower.
            assert shared_part(best, true) > 0.95 and 0.7 < best.width / true.width < 1, (true, best)
    assert find_faces(picture_with_faces((800, 600), [])) == []
    print("test_finds_drawn_faces: OK")


def test_says_what_is_missing(folder):
    """Without the model or OpenCV: one clear message, no crash, and no list of faces."""
    picture = picture_with_faces((300, 200), [])
    for target, name, value, advice in [
            (detector, "MODEL_PATH", os.path.join(folder, "nothing.onnx"), "mosaica.faces.fetch_model"),
            (importlib.util, "find_spec", lambda name: None, "pip install opencv-python-headless")]:
        can_find_faces.cache_clear()  # forget the answer from earlier tests
        with patch.object(target, name, value), contextlib.redirect_stdout(io.StringIO()) as printed:
            assert [find_faces(picture) for _ in range(3)] == [None, None, None]
        assert printed.getvalue().count("[faces]") == 1 and advice in printed.getvalue(), printed.getvalue()
    can_find_faces.cache_clear()
    print("test_says_what_is_missing: OK")


def test_answers_are_remembered(folder):
    """The model looks at every photo only once, until the photo changes."""
    path, cache_dir = os.path.join(folder, "photo.png"), os.path.join(folder, "cache")
    picture_with_faces((300, 200), []).save(path)
    face = Face(0.1, 0.2, 0.3, 0.4)
    with patch.object(detector, "find_faces", return_value=None) as look:
        assert faces_in_file(path, cache_dir) is None
        look.return_value = [face]  # the model was downloaded in the meantime
        assert faces_in_file(path, cache_dir) == [face] and look.call_count == 2
        assert faces_in_file(path, cache_dir) == [face] and look.call_count == 2
        look.return_value = []
        picture_with_faces((300, 210), []).save(path)
        assert faces_in_file(path, cache_dir) == [] == faces_in_file(path, cache_dir) and look.call_count == 3
        assert faces_in_file(path) == [] and look.call_count == 4, "without a cache folder nothing is kept"
    print("test_answers_are_remembered: OK")


def test_download_is_checked(folder):
    """A file with the wrong checksum is never saved."""
    path = os.path.join(folder, "model.onnx")
    with patch.object(fetch_model, "MODEL_PATH", path), \
            patch.object(fetch_model.urllib.request, "urlopen", side_effect=lambda *_, **__: io.BytesIO(b"something")):
        try:
            fetch_model.fetch_model()
        except ValueError as error:
            assert "checksum" in str(error) and not os.path.exists(path)
        else:
            raise AssertionError("expected ValueError")
        with patch.object(fetch_model, "MODEL_SHA256", hashlib.sha256(b"something").hexdigest()):
            fetch_model.fetch_model()
        assert os.path.exists(path)
    print("test_download_is_checked: OK")


def test_compare():
    """One face is found a bit off, one is missed and one detection is nobody."""
    marked = {"mother": (0.1, 0.1, 0.3, 0.4), "child": (0.5, 0.5, 0.6, 0.7)}
    near, nobody = Face(0.12, 0.1, 0.3, 0.38), Face(0.8, 0.8, 0.9, 0.9)
    assert compare(marked, [nobody, near]) == ({"mother": near, "child": None}, [nobody])
    print("test_compare: OK")


if __name__ == "__main__":
    test_finds_drawn_faces()
    test_compare()
    for test in (test_says_what_is_missing, test_answers_are_remembered, test_download_is_checked):
        with tempfile.TemporaryDirectory() as folder:
            test(folder)
    print("\nAll face tests passed.")
