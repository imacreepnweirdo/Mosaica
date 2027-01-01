"""
Check the web page's server without opening a browser. Needs Flask but no CNN weights.

    python -m mosaica.tests.test_web
"""

import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from unittest.mock import patch

import numpy as np
from PIL import Image

from mosaica import cli
from mosaica.tests.test_crops import colorful_photo
from mosaica.tests.test_printing import near, pdf_boxes, png_mm
from mosaica.web import app as web
from mosaica.web import jobs, maker
from mosaica.web.make import Messages, build_config, check_settings

SMALL = {"paper": "10x15cm", "dpi": 150, "tiles": "number", "tiles_across": 40}


def photo_bytes(seed, size=(480, 320), format="PNG"):
    buffer = io.BytesIO()
    colorful_photo(seed, size).save(buffer, format)
    return buffer.getvalue()


def send(client, job_id, kind, data, name="a.png", **options):
    return client.post(f"/jobs/{job_id}/{kind}", data=data, headers={"X-File-Name": name}, **options)


def new_job(client, count=12):
    job_id = client.post("/jobs").get_json()["id"]
    assert send(client, job_id, "main", photo_bytes(99)).get_json() == {"skipped": None}
    for i in range(count):
        assert send(client, job_id, "photos", photo_bytes(i), f"IMG {i}.png").get_json() == {"skipped": None}
    return job_id


def status(client, job_id):
    return client.get(f"/jobs/{job_id}").get_json()


def make(client, job_id, kind, **settings):
    response = client.post(f"/jobs/{job_id}/make/{kind}", json={**SMALL, **settings})
    assert response.status_code == 202, response.get_json()
    return wait(client, job_id)


def wait(client, job_id):
    for _ in range(300):
        job = status(client, job_id)
        if job["making"]["state"] not in ("waiting", "running"):
            return job
        time.sleep(0.1)
    raise AssertionError(job)


def made(client, job_id, name):
    response = client.get(f"/jobs/{job_id}/made/{name}")
    assert response.status_code == 200
    data = response.data
    response.close()
    return data


def test_settings():
    """The page starts with the normal defaults of the command line."""
    config, options = build_config("x", "main.jpg", check_settings({}), "a.png")
    normal = cli.MosaicConfig("photo", "", "")
    for name in ("tiles_across", "larger_tiles", "overlay", "large_photo_percent", "color_shift", "variety",
                 "avoid_radius", "soft_order", "matcher", "crops", "every_photo", "use_faces"):
        assert getattr(config, name) == getattr(normal, name), name
    assert options == cli.PrintOptions()
    for wrong in ({"overlay": 31}, {"overlay": "5"}, {"overlay": True}, {"dpi": 99}, {"fit": "x"}, {"paper": "B9"},
                  {"paper": 3}, {"paper": "9999x9999mm"}, {"codebook_dir": "C:/"}, [], None):
        try:
            check_settings(wrong)
        except ValueError:
            continue
        raise AssertionError(f"{wrong} should be refused")
    print("test_settings: OK")


def test_messages():
    sent = []
    messages = Messages(lambda **what: sent.append(what))
    for line in ("[codebook] reading photo 10 of 40", "[grid] warning: small", "[print] saved -> C:/secret/a.png",
                 "[grid] warning: small", "[large] 1: photo_001.jpg at column 3, row 4", "[print] a normal tile is 2 mm"):
        print(line, file=messages)
    assert sent == [{"stage": "Cutting tiles from the photos", "percent": 25}]
    assert messages.sorted() == (["a normal tile is 2 mm"], ["small"])
    print("test_messages: OK")


def test_whole_job(client, folder):
    """Upload, star, order, preview and print. The print is the same as from the command line."""
    page = client.get("/")
    assert page.status_code == 200
    job_id = new_job(client)
    job = status(client, job_id)
    order = [{"number": photo["number"], "starred": photo["name"] in ("IMG 3.png", "IMG 10.png")}
             for photo in reversed(job["photos"])]
    assert [photo["name"] for photo in job["photos"]][-2:] == ["IMG 10.png", "IMG 11.png"], "2 before 10"
    job = client.put(f"/jobs/{job_id}/photos", json={"photos": order}).get_json()
    assert job["photos"][0]["name"] == "IMG 11.png" and job["sorted_by_hand"]
    assert client.put(f"/jobs/{job_id}/photos", json={"photos": order[1:]}).status_code == 409
    assert Image.open(io.BytesIO(client.get(f"/jobs/{job_id}/thumbnails/3").data)).format == "JPEG"

    job = make(client, job_id, "preview")
    assert job["making"]["state"] == "done", job["making"]
    preview = job["preview"]
    assert "normal tile is 3.8 mm" in preview["sizes"], preview
    assert "at 150 dots per inch" in preview["notes"][0], "about the print, not the preview"
    assert any("main photo has only" in text for text in preview["warnings"])
    assert not any("photo_0" in text or "--" in text for text in preview["warnings"] + preview["notes"])
    small = Image.open(io.BytesIO(made(client, job_id, "preview.jpg")))
    assert small.size == Image.open(io.BytesIO(made(client, job_id, "photo.jpg"))).size and 560 < small.width <= 640

    job = make(client, job_id, "print")
    store_folder = client.application.store.get(job_id).folder
    printed = os.path.join(store_folder, "made", "print")
    assert near(pdf_boxes(printed + ".pdf")[0], (150, 100), 0.001) and near(png_mm(printed + ".png"), (150, 100), 0.2)
    with contextlib.redirect_stdout(io.StringIO()):
        cli.main(["--mode", "photo", "--target", os.path.join(store_folder, "main.png"), "--output",
                  os.path.join(folder, "cli.png"), "--codebook-dir", os.path.join(store_folder, "photos"),
                  "--photo-list", os.path.join(store_folder, "photos.json"), "--no-cache", "--tiles-across", "40",
                  "--print-size", "10x15cm", "--dpi", "150"])
    whole = np.asarray(Image.open(printed + ".png"))
    assert np.array_equal(whole, np.asarray(Image.open(os.path.join(folder, "cli.png"))))
    # Roughly the same picture; test_preview() in test_printing.py compares the tiles.
    a, b = (np.asarray(picture.convert("RGB").resize((160, 107), Image.BOX)).astype(int)
            for picture in (small, Image.open(printed + ".png")))
    assert 2 * np.abs(a - b).mean() < np.abs(a - b[:, ::-1]).mean()
    assert made(client, job_id, "print.pdf").startswith(b"%PDF")

    # A change makes the results out of date, and a restart keeps the job.
    client.delete(f"/jobs/{job_id}/photos/1")
    job = status(client, job_id)
    assert job["version"] > job["preview"]["version"] and len(job["photos"]) == 11
    restarted = web.create_app(client.application.store.folder).test_client()
    assert status(restarted, job_id)["photos"] == job["photos"]
    print("test_whole_job: OK")
    return job_id


def test_skipped_files(client):
    job_id = new_job(client, 2)
    assert send(client, job_id, "photos", b"text", "notes%20%3Cb%3E.txt").get_json()["skipped"]["name"] == "notes <b>.txt"
    assert "IMG 0.png" in send(client, job_id, "photos", photo_bytes(0), "copy.png").get_json()["skipped"]["reason"]
    assert "over 50 MB" in send(client, job_id, "photos", b"", content_length=51 * jobs.MB).get_json()["skipped"]["reason"]
    assert "damaged" in send(client, job_id, "main", b"text").get_json()["skipped"]["reason"]
    job = status(client, job_id)
    assert len(job["skipped"]) == 3 and len(job["photos"]) == 2 and job["main"]
    assert client.delete(f"/jobs/{job_id}/skipped").get_json()["skipped"] == []
    folder = client.application.store.get(job_id).folder
    assert not [name for name in os.listdir(folder) if name.endswith(".part")]
    client.delete(f"/jobs/{job_id}")
    print("test_skipped_files: OK")


def test_stop_and_delete(client, used):
    """Deleting works while the mosaic is being made, and nothing stays on the disk."""
    store = client.application.store
    job_id = new_job(client, 3)
    path = f"/jobs/{job_id}"
    client.post(path + "/make/preview", json=SMALL)
    assert send(client, job_id, "photos", photo_bytes(50)).status_code == 409, "not while it is being made"
    while status(client, job_id)["making"]["state"] == "waiting":
        time.sleep(0.02)
    assert client.post(path + "/stop").get_json()["making"]["state"] == "stopped"
    assert make(client, job_id, "preview")["making"]["state"] == "done", "works again after a stop"

    client.post(path + "/make/print", json=SMALL)
    time.sleep(1)
    process = store.get(job_id).making.process
    assert client.delete(path).get_json() == {"gone": True}
    assert process.poll() is not None
    assert client.get(path).status_code == 404 and client.get(path + "/thumbnails/0").status_code == 404
    assert client.delete(f"/jobs/{used}").get_json() == {"gone": True}
    time.sleep(1)
    assert os.listdir(store.folder) == []
    print("test_stop_and_delete: OK")


def test_failures(client):
    """A program that breaks does not take the page down."""
    job_id = client.post("/jobs").get_json()["id"]
    path = f"/jobs/{job_id}/make/preview"
    assert "main photo" in client.post(path, json=SMALL).get_json()["error"]
    send(client, job_id, "main", photo_bytes(1))
    assert "tile photos" in client.post(path, json=SMALL).get_json()["error"]
    assert client.post(path, json={"dpi": 5}).status_code == 400
    send(client, job_id, "photos", photo_bytes(2))
    job = make(client, job_id, "print", paper="200x200cm", dpi=600)
    assert job["making"]["state"] == "failed" and "GB of free memory" in job["making"]["error"], job["making"]
    job = make(client, job_id, "preview", paper="5x200cm", orientation="portrait", tiles_across=120)
    assert "another print size" in job["making"]["error"], job["making"]
    with patch.object(maker, "PARENT_FOLDER", "C:/nothing"), \
            patch.dict(os.environ, {"PYTHONPATH": ""}), tempfile.TemporaryDirectory() as elsewhere:
        start = os.getcwd()
        os.chdir(elsewhere)
        try:
            job = make(client, job_id, "preview")
        finally:
            os.chdir(start)
    assert "stopped unexpectedly" in job["making"]["error"]
    client.delete(f"/jobs/{job_id}")
    print("test_failures: OK")


def test_refuses_other_sites(client):
    job_id = new_job(client, 1)
    path = f"/jobs/{job_id}"
    for headers in ({"Origin": "http://evil.example"}, {"Origin": "null"}, {"Host": "evil.example"}):
        assert client.post("/jobs", headers=headers).status_code == 403
        assert client.delete(path, headers=headers).status_code == 403
    for address in ("/jobs/../../.env", path + "/made/job.json", path + "/made/..%5Cjob.json", path + "/made/print.pdf",
                    path + "/thumbnails/7", f"/jobs/{'0' * 32}"):
        assert client.get(address).status_code == 404, address
    response = client.get(path + "/thumbnails/1")
    assert response.headers["Cache-Control"] == "no-store" and "'self'" in response.headers["Content-Security-Policy"]
    response.close()
    client.delete(path)
    print("test_refuses_other_sites: OK")


def test_crash(folder):
    """Kill the real server while it makes a mosaic. The maker stops too, and a new start cleans up."""
    jobs_folder = os.path.join(folder, "crash")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]

    def start():
        server = subprocess.Popen([sys.executable, "-m", "mosaica.web.app", "--port", str(port), "--jobs-dir", jobs_folder,
                                   "--delete-after", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(200):
            try:
                ask("GET", "/")
                return server
            except OSError:
                time.sleep(0.1)
        raise AssertionError("the server did not start")

    def ask(method, path, data=None, **headers):
        address = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, headers, method=method)
        with urllib.request.urlopen(address) as answer:
            return answer.read()

    server = start()
    path = "/jobs/" + json.loads(ask("POST", "/jobs"))["id"]
    ask("POST", path + "/main", photo_bytes(99))
    for i in range(8):
        ask("POST", path + "/photos", photo_bytes(i))
    ask("POST", path + "/make/print", json.dumps({**SMALL, "tiles_across": 120}).encode(), **{"Content-Type": "application/json"})
    while (state := json.loads(ask("GET", path))["making"]["state"]) == "waiting":
        time.sleep(0.01)
    assert state == "running", state
    server.kill()  # at once: a fast computer needs little time for the whole print
    server.wait()
    time.sleep(1)
    job_folder = os.path.join(jobs_folder, os.listdir(jobs_folder)[0])
    before = jobs.folder_size(job_folder)
    time.sleep(2)
    assert jobs.folder_size(job_folder) == before, "nothing is still being made"

    server = start()
    job = json.loads(ask("GET", path))
    assert len(job["photos"]) == 8 and job["making"] is None and job["print"] is None, "the job can be continued"
    server.kill()
    server.wait()

    an_hour_ago = time.time() - 3601
    os.utime(os.path.join(job_folder, "job.json"), (an_hour_ago, an_hour_ago))
    server = start()
    try:
        assert os.listdir(jobs_folder) == [], "its time was over while the server was not running"
    finally:
        server.kill()
        server.wait()
    print("test_crash: OK")


if __name__ == "__main__":
    test_settings()
    test_messages()
    with tempfile.TemporaryDirectory() as folder:
        client = web.create_app(os.path.join(folder, "jobs")).test_client()
        used = test_whole_job(client, folder)
        test_skipped_files(client)
        test_refuses_other_sites(client)
        test_failures(client)
        test_stop_and_delete(client, used)
        test_crash(folder)
    print("\nAll web tests passed.")
