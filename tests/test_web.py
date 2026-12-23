"""
Check the web demo without opening a browser. Needs Flask but no CNN weights.

    python -m mosaica.tests.test_web
"""

import io
import os
import shutil
import tempfile
import time

import numpy as np
from PIL import Image

from mosaica.tests.test_smoke import make_fixtures
from mosaica.web import app as web

FORM = {"tiles_across": "20", "tile_size": "24", "matcher": "color",
        "color_shift": "30", "variety": "10", "avoid_radius": "2"}


def photo_bytes(size=(200, 120)):
    pixels = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def post(client, photo=None, headers=None, **changes):
    data = {**FORM, **changes}
    if photo is not None:
        data["photo"] = (io.BytesIO(photo), "photo.png")
    return client.post("/jobs", data=data, headers=headers)


def test_makes_a_mosaic(client):
    assert client.get("/").status_code == 200
    job_id = post(client, photo_bytes()).get_json()["id"]

    for _ in range(100):
        job = client.get(f"/jobs/{job_id}").get_json()
        if job["state"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["state"] == "done", job
    assert job["percent"] == 100

    response = client.get(f"/jobs/{job_id}/mosaic?download=1")
    assert "attachment" in response.headers["Content-Disposition"]
    assert Image.open(io.BytesIO(response.data)).size == (20 * 24, 12 * 24)
    response.close()
    print("test_makes_a_mosaic: OK")


def test_refuses_bad_input(client):
    photo = photo_bytes()
    assert post(client).status_code == 400                               # no photo
    assert post(client, b"this is not a picture").status_code == 400
    assert post(client, photo, tiles_across="9999").status_code == 400
    assert post(client, photo, tile_size="abc").status_code == 400
    assert post(client, photo, matcher="other").status_code == 400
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
        test_refuses_bad_input(client)
        test_refuses_other_sites(client)
        print("\nAll web tests passed.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
