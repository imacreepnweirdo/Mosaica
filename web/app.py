"""
A small local web page for making mosaics.

    python -m mosaica.web.app --codebook-dir mosaica/examples/photos

Then open http://127.0.0.1:5000 in a browser on this computer.

How it fits together: the browser uploads a photo and gets back a job number.
A background thread runs the normal pipeline, one job at a time. Meanwhile
the page asks twice a second how far that job is.
"""

import argparse
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

from mosaica.codebook.loader import load_codebook
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.grid import gridded_size
from mosaica.core.overlay import MAX_OVERLAY
from mosaica.core.photo import PhotoError, open_photo, photo_size
from mosaica.core.pipeline import run_config
from mosaica.faces.grid_plan import MOST_ACROSS, WITHOUT_FACES, plan_grid

CELL = 16  # matching always uses 16 px cells

MAX_UPLOAD_MB = 20
MAX_UPLOAD_PIXELS = 60_000_000     # a small file can unpack into a gigantic picture
MAX_ACROSS = MOST_ACROSS           # the most that "auto" chooses: 120
MAX_CELLS = 26_000                 # enough for a tall phone photo (9:16) at 120 across
MAX_OUTPUT_PIXELS = 60_000_000
MAX_JOBS_KEPT = 5                  # older pictures are deleted

FORMATS = ["JPEG", "PNG", "WEBP", "BMP", "HEIF"]  # HEIF includes the .heic files iPhones make


class BadRequest(Exception):
    """Something the user can fix; the message is shown on the page."""


def read_number(name, low, high):
    """Read a whole number from the form and check its range."""
    try:
        value = int(request.form[name])
    except (KeyError, ValueError):
        raise BadRequest(f"{name} must be a whole number.")
    if not low <= value <= high:
        raise BadRequest(f"{name} must be between {low} and {high}.")
    return value


def read_photo():
    """Check the uploaded file before unpacking it, then return it as an RGB picture."""
    upload = request.files.get("photo")
    if upload is None or not upload.filename:
        raise BadRequest("Choose a photo first.")
    try:
        width, height = photo_size(upload.stream, FORMATS)  # only reads the header
        if width * height > MAX_UPLOAD_PIXELS:
            raise BadRequest(f"That photo is too large ({width} x {height} pixels).")
        upload.stream.seek(0)
        return open_photo(upload.stream, FORMATS)
    except PhotoError as error:
        raise BadRequest(f"That photo cannot be used: {error}. Use a JPEG, PNG, WebP, BMP or HEIC photo.")


def create_app(codebook_dir, cache_dir="cache", embedding_extractor=None):
    """embedding_extractor: a stand-in for the CNN, used by the tests."""
    # Loading the tiles now reports unusable photos when the server starts, and
    # leaves them in the cache, so the first mosaic does not have to wait.
    photo_count = len(load_codebook(codebook_dir, CELL, CELL, cache_dir, crops=MosaicConfig.crops,
                                    use_faces=MosaicConfig.use_faces).photos)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

    work_dir = tempfile.TemporaryDirectory(prefix="mosaica_")  # deleted when the server stops
    worker = ThreadPoolExecutor(max_workers=1)
    jobs = {}
    lock = threading.Lock()

    def job_file(job_id, name):
        return os.path.join(work_dir.name, f"{job_id}_{name}")

    def forget_old_jobs():
        """Called with the lock held. Deletes the oldest finished jobs."""
        finished = [job_id for job_id, job in jobs.items() if job["state"] in ("done", "failed")]
        for job_id in finished[:-MAX_JOBS_KEPT]:
            del jobs[job_id]
            for name in ("target.png", "mosaic.png"):
                if os.path.exists(job_file(job_id, name)):
                    os.remove(job_file(job_id, name))

    def run_job(job_id, config):
        job = jobs[job_id]
        job["state"] = "running"
        start = time.perf_counter()

        def progress(done, total):
            job["percent"] = 100 * done // total

        try:
            renderer = build_renderer(config, embedding_extractor=embedding_extractor)
            mosaic = run_config(config, renderer, batch_size=32, progress=progress)
            job.update(width=mosaic.width, height=mosaic.height, seconds=round(time.perf_counter() - start, 1),
                       state="done")
        except Exception:
            app.logger.exception("job %s failed", job_id)
            job.update(state="failed", error="Making the mosaic failed. The server window shows the details.")
        with lock:
            forget_old_jobs()

    @app.before_request
    def only_this_computer():
        """
        Listening on 127.0.0.1 keeps other computers out, but another web site
        open in the same browser could still send requests here. Browsers say
        which site a request came from, so refuse anything that is not us.
        """
        if urlsplit("//" + request.host).hostname not in ("127.0.0.1", "localhost"):
            return jsonify(error="Open this page as 127.0.0.1."), 403
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            return jsonify(error="Requests from other sites are not allowed."), 403

    @app.errorhandler(BadRequest)
    def bad_request(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error=f"That file is over {MAX_UPLOAD_MB} MB."), 413

    @app.get("/")
    def index():
        return render_template(
            "index.html", photo_count=photo_count, max_upload_mb=MAX_UPLOAD_MB, max_across=MAX_ACROSS,
            max_overlay=round(100 * MAX_OVERLAY),
            defaults={"tiles_across": WITHOUT_FACES,  # for those who choose it themselves
                      "overlay": round(100 * MosaicConfig.overlay),
                      "color_shift": round(100 * MosaicConfig.color_shift),
                      "variety": round(100 * MosaicConfig.variety),
                      "avoid_radius": max(1, MosaicConfig.avoid_radius)})

    @app.post("/jobs")
    def start_job():
        grid = request.form.get("grid")
        across = "auto" if grid in ("auto", "auto_larger") else read_number("tiles_across", 5, MAX_ACROSS)
        tile_size = read_number("tile_size", 8, 128)
        overlay = read_number("overlay", 0, round(100 * MAX_OVERLAY)) / 100
        color_shift = read_number("color_shift", 0, 100) / 100
        variety = read_number("variety", 0, 100) / 100
        avoid_radius = read_number("avoid_radius", 1, 4)
        matcher = request.form.get("matcher")
        if matcher not in ("color", "embedding", "hybrid"):
            raise BadRequest("Unknown matcher.")

        photo = read_photo()
        job_id = uuid.uuid4().hex
        config = MosaicConfig(
            mode="photo", target_path=job_file(job_id, "target.png"), output_path=job_file(job_id, "mosaic.png"),
            tile_width=CELL, tile_height=CELL, output_tile_width=tile_size, tiles_across=across,
            larger_tiles=grid == "auto_larger", overlay=overlay,
            codebook_dir=codebook_dir, cache_dir=cache_dir, matcher=matcher,
            color_shift=color_shift, variety=variety, avoid_radius=avoid_radius)
        config, notes = plan_grid(config, photo)
        across = config.tiles_across
        cells = across * gridded_size(photo.width, photo.height, CELL, CELL, tiles_across=across)[1] // CELL
        if cells > MAX_CELLS:
            raise BadRequest(f"That needs {cells} tiles; the limit is {MAX_CELLS}. Use fewer tiles across.")
        if cells * tile_size ** 2 > MAX_OUTPUT_PIXELS:
            raise BadRequest("The finished picture would be too large. Use fewer or smaller tiles.")

        # A photo with more detail than the mosaic can show only costs memory.
        widest = across * max(tile_size, CELL)
        if photo.width > widest:
            photo = photo.resize((widest, max(1, round(widest * photo.height / photo.width))), Image.LANCZOS)
        photo.save(job_file(job_id, "target.png"), compress_level=1)  # 1: a bigger file, but much faster

        with lock:
            if sum(job["state"] in ("waiting", "running") for job in jobs.values()) >= MAX_JOBS_KEPT:
                raise BadRequest("Too many mosaics are waiting. Try again when one is done.")
            jobs[job_id] = {"state": "waiting", "percent": 0, "notes": notes}
        worker.submit(run_job, job_id, config)
        return jsonify(id=job_id), 202

    @app.get("/jobs/<job_id>")
    def job_status(job_id):
        if job_id not in jobs:
            return jsonify(error="That mosaic no longer exists."), 404
        return jsonify(jobs[job_id])

    @app.get("/jobs/<job_id>/<any(target, mosaic):name>")
    def job_picture(job_id, name):
        # Looking the job up first means only numbers we made ourselves reach the file system.
        if jobs.get(job_id, {}).get("state") != "done":
            return jsonify(error="That picture is not ready."), 404
        return send_file(job_file(job_id, f"{name}.png"), mimetype="image/png",
                         as_attachment="download" in request.args, download_name="mosaic.png")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--codebook-dir", required=True, help="Folder of photos to use as tiles")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    # 127.0.0.1 means "this computer only", and is deliberately not an option.
    create_app(args.codebook_dir, args.cache_dir).run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
