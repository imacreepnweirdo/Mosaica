"""
Check the web demo without opening a browser. Needs Flask but no CNN weights.

    python -m mosaica.tests.test_web
"""

import io
import os
import shutil
import tempfile
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_config
from mosaica.faces import grid_plan
from mosaica.faces.detector import Face
from mosaica.tests.phone_photos import (difference, orientation_note, save_rotated_heic, save_rotated_jpeg,
                                        stored_sideways, upright_photo)
from mosaica.tests.test_smoke import make_fixtures
from mosaica.web import app as web

FORM = {"tiles_across": "20", "tile_size": "24", "matcher": "color", "overlay": "10",
        "color_shift": "30", "variety": "10", "avoid_radius": "2"}


def photo_bytes(size=(200, 120)):
    pixels = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def finished(client, response):
    """Wait until a job is done and return its details."""
    assert response.status_code == 202, response.get_json()
    job_id = response.get_json()["id"]
    for _ in range(100):
        job = client.get(f"/jobs/{job_id}").get_json()
        if job["state"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["state"] == "done", job
    return job_id, job


def post(client, photo=None, headers=None, **changes):
    data = {**FORM, **changes}
    if photo is not None:
        data["photo"] = (io.BytesIO(photo), "photo.png")
    return client.post("/jobs", data=data, headers=headers)


def test_makes_a_mosaic(client):
    assert client.get("/").status_code == 200
    job_id, job = finished(client, post(client, photo_bytes()))
    assert job["percent"] == 100

    response = client.get(f"/jobs/{job_id}/mosaic?download=1")
    assert "attachment" in response.headers["Content-Disposition"]
    assert Image.open(io.BytesIO(response.data)).size == (20 * 24, 12 * 24)
    response.close()
    print("test_makes_a_mosaic: OK")


def test_same_as_command_line(client, codebook_dir, folder):
    """The page starts with the normal defaults, and makes the same mosaic as the command line would."""
    page = client.get("/").get_data(as_text=True)
    assert "Tiles come from 20 photos" in page
    for name, value in [("tiles_across", 100), ("overlay", 20), ("color_shift", 45), ("variety", 10)]:
        slider = next(line for line in page.splitlines() if f'name="{name}"' in line)
        assert f'value="{value}"' in slider, slider

    photo = os.path.join(folder, "photo.png")
    with open(photo, "wb") as f:
        f.write(photo_bytes())
    config = MosaicConfig(mode="photo", target_path=photo, output_path=os.path.join(folder, "expected.png"),
                          codebook_dir=codebook_dir, cache_dir=os.path.join(folder, "cache"),
                          tiles_across=20, output_tile_width=24, overlay=0.1, color_shift=0.3)
    expected = run_config(config, build_renderer(config))

    job_id, _ = finished(client, post(client, photo_bytes()))
    response = client.get(f"/jobs/{job_id}/mosaic")
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(response.data))), np.asarray(expected))
    response.close()
    print("test_same_as_command_line: OK")


def test_automatic_grid(client, folder):
    """The page starts with the grid from the faces, says what it chose, and keeps nothing about an upload."""
    page = client.get("/").get_data(as_text=True)
    assert page.index('<option value="auto">') < page.index('<option value="number">'), "the first one is chosen"
    with patch.object(grid_plan, "find_faces", return_value=[Face(0.4, 0.2, 0.6, 0.7)]):
        before = set(os.listdir(os.path.join(folder, "cache")))
        _, job = finished(client, post(client, photo_bytes(), grid="auto"))
        _, larger = finished(client, post(client, photo_bytes(), grid="auto_larger"))
    assert job["width"] == 100 * 24 and "100 tiles across" in job["notes"][0], job
    assert larger["width"] == 80 * 24 and "80 tiles across" in larger["notes"][0], larger
    assert not any(name.startswith("faces") for name in set(os.listdir(os.path.join(folder, "cache"))) - before)
    print("test_automatic_grid: OK")


def test_phone_uploads(client):
    """Sideways JPEG, iPhone HEIC and the two-pictures-in-one JPEG (MPO) some phones save all work."""
    def save_rotated_mpo(photo, path, number):
        stored = stored_sideways(photo, number)
        stored.save(path, format="MPO", quality=95, exif=orientation_note(number), save_all=True,
                    append_images=[stored.resize((48, 32))])

    upright = upright_photo()
    for save in (save_rotated_jpeg, save_rotated_heic, save_rotated_mpo):
        buffer = io.BytesIO()
        buffer.name = "photo.jpg"  # tells Pillow which format to write
        save(upright, buffer, 6)
        job_id, job = finished(client, post(client, buffer.getvalue()))
        response = client.get(f"/jobs/{job_id}/target")
        shown = Image.open(io.BytesIO(response.data)).convert("RGB")
        response.close()
        assert difference(shown, upright.resize(shown.size, Image.LANCZOS)) < 5, save.__name__
    print("test_phone_uploads: OK")


def test_refuses_bad_input(client):
    photo = photo_bytes()
    assert post(client).status_code == 400                               # no photo
    assert post(client, b"this is not a picture").status_code == 400
    assert post(client, photo, tiles_across="9999").status_code == 400
    assert post(client, photo, tile_size="abc").status_code == 400
    assert post(client, photo, matcher="other").status_code == 400
    assert post(client, photo, overlay="31").status_code == 400
    assert post(client, photo_bytes((20, 4000)), tiles_across="100").status_code == 400  # far too many cells
    assert post(client, b"x" * (web.MAX_UPLOAD_MB * 1024 * 1024 + 1)).status_code == 413
    print("test_refuses_bad_input: OK")


def test_refuses_other_sites(client):
    assert post(client, photo_bytes(), headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/jobs/../../.env/mosaic").status_code == 404
    print("test_refuses_other_sites: OK")


if __name__ == "__main__":
    tmp_dir = tempfile.mkdtemp()
    try:
        codebook_dir, _ = make_fixtures(tmp_dir)
        client = web.create_app(codebook_dir, cache_dir=os.path.join(tmp_dir, "cache")).test_client()
        test_makes_a_mosaic(client)
        test_same_as_command_line(client, codebook_dir, tmp_dir)
        test_automatic_grid(client, tmp_dir)
        test_phone_uploads(client)
        test_refuses_bad_input(client)
        test_refuses_other_sites(client)
        print("\nAll web tests passed.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
