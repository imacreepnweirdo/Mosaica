"""
A web page on this computer for making a mosaic from your own photos.

    python -m mosaica.web.app

Then open http://127.0.0.1:5000 in a browser on this computer.

How it fits together:
    app.py      answers the browser (this file)
    jobs.py     a private folder for each job, limits, deletion
    photos.py   checks uploads, thumbnails, copies, order and stars
    maker.py    starts make.py, which runs the normal pipeline
"""

import argparse
import importlib.util
import os
import secrets
import tempfile
from urllib.parse import unquote, urlsplit

from flask import Flask, jsonify, render_template, request, send_file

from mosaica.core.photo import PhotoError
from mosaica.printing.layout import PAPERS
from mosaica.web import photos
from mosaica.web.jobs import MAX_FILE_MB, MAX_PHOTOS, MB, JobStore, LimitError
from mosaica.web.make import NUMBERS, check_settings, default_settings
from mosaica.web.maker import Maker

MADE_FILES = {"preview.jpg": "preview", "photo.jpg": "preview", "preview_crop.jpg": "preview",
              "print.png": "print", "print.pdf": "print"}
MOST_SKIPPED_SHOWN = 300


class Problem(Exception):
    """Something the user can fix; the message is shown on the page."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def create_app(jobs_folder, delete_after_hours=24.0):
    store = JobStore(jobs_folder, delete_after_hours)
    store.keep_cleaning()
    maker = Maker()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MB  # photos have their own limit, see upload()
    app.store = store  # for the tests

    def find_job(job_id, for_change=False):
        job = store.get(job_id)
        if job is None or job.deleted:
            raise Problem("This mosaic no longer exists. It was deleted, by you or because its time was over.", 404)
        if for_change and job.making and not job.making.finished:
            raise Problem("Wait until the mosaic is finished, or stop it first.", 409)
        return job

    def describe(job):
        data = job.data
        return jsonify(
            id=job.id, main=data["main"], photos=data["photos"], skipped=data["skipped"], settings=data["settings"],
            sorted_by_hand=data["sorted_by_hand"], version=data["version"], preview=data["preview"],
            print=data["print"], making=job.making and job.making.describe(),
            hours_left=round(store.time_left(job.folder) / 3600, 2))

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

    @app.after_request
    def keep_private(response):
        response.headers["Cache-Control"] = "no-store"  # else the browser keeps copies of the photos on the disk
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.errorhandler(Problem)
    def problem(error):
        return jsonify(error=str(error)), error.status

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error="That is too large."), 413

    @app.errorhandler(500)
    def unexpected(error):
        return jsonify(error="Something went wrong. The server window shows the details."), 500

    @app.get("/")
    def index():
        return render_template(
            "index.html", papers=PAPERS, normal=default_settings(), numbers=NUMBERS, max_photos=MAX_PHOTOS,
            max_file_mb=MAX_FILE_MB, hours=delete_after_hours,
            has_torch=importlib.util.find_spec("torch") is not None)

    @app.post("/jobs")
    def create_job():
        try:
            return describe(store.create()), 201
        except LimitError as error:
            raise Problem(str(error), 409)

    @app.get("/jobs/<job_id>")
    def job_status(job_id):
        return describe(find_job(job_id))

    @app.delete("/jobs/<job_id>")
    def delete_job(job_id):
        gone = store.delete(find_job(job_id))
        return jsonify(gone=gone), 200 if gone else 202

    @app.post("/jobs/<job_id>/<any(main, photos):kind>")
    def upload(job_id, kind):
        """
        One photo is the whole body of the request. So it goes straight into the job's
        folder, and never into the temporary files that a normal upload form makes.
        """
        job = find_job(job_id, for_change=True)
        name = photos.shown_name(unquote(request.headers.get("X-File-Name", "")))
        size = request.content_length
        if size is None:
            raise Problem("The size of the upload is missing.", 411)
        request.max_content_length = MAX_FILE_MB * MB

        def skip(reason):
            """Carry on with the other photos, but remember what was left out and why."""
            skipped = {"name": name, "reason": str(reason)}
            if kind == "photos":
                with job.lock:
                    if not job.deleted:
                        job.data["skipped"] = [*job.data["skipped"], skipped][-MOST_SKIPPED_SHOWN:]
                        job.save()
            return jsonify(skipped=skipped)

        try:
            key = store.reserve(job, size, kind == "photos")
        except LimitError as error:
            return skip(error)
        path = job.path(f"upload_{secrets.token_hex(8)}.part")
        try:
            photos.receive(request.stream, path, size, job)
            with job.lock:
                find_job(job_id, for_change=True)  # it may be deleted or started by now
                if kind == "main":
                    photos.set_main(job, path, name)
                    return jsonify(skipped=None)
                skipped = photos.add_photo(job, path, name)
                if skipped:
                    job.data["skipped"] = [*job.data["skipped"], skipped][-MOST_SKIPPED_SHOWN:]
                    job.save()
                return jsonify(skipped=skipped)
        except PhotoError as error:
            return skip(error)
        finally:
            del job.incoming[key]
            if os.path.exists(path):
                os.remove(path)

    @app.put("/jobs/<job_id>/photos")
    def change_order(job_id):
        job = find_job(job_id, for_change=True)
        with job.lock:
            if not photos.set_order(find_job(job_id, for_change=True), (request.get_json() or {}).get("photos")):
                raise Problem("The photos changed in the meantime. Load the page again.", 409)
            return describe(job)

    @app.post("/jobs/<job_id>/sort")
    def sort_by_date(job_id):
        job = find_job(job_id, for_change=True)
        with job.lock:
            photos.sort_by_date(find_job(job_id, for_change=True))
            return describe(job)

    @app.delete("/jobs/<job_id>/photos/<int:number>")
    def remove_photo(job_id, number):
        job = find_job(job_id, for_change=True)
        with job.lock:
            photos.remove_photo(find_job(job_id, for_change=True), number)
            return describe(job)

    @app.delete("/jobs/<job_id>/skipped")
    def clear_skipped(job_id):
        job = find_job(job_id)
        with job.lock:
            find_job(job_id).data["skipped"] = []
            job.save()
            return describe(job)

    @app.post("/jobs/<job_id>/make/<any(preview, print):kind>")
    def start_making(job_id, kind):
        job = find_job(job_id, for_change=True)
        try:
            settings = check_settings(request.get_json())
        except ValueError as error:
            raise Problem(str(error)[:1].upper() + str(error)[1:] + ".")
        with job.lock:
            find_job(job_id, for_change=True)
            if job.incoming:
                raise Problem("Wait until all photos are uploaded.", 409)
            if not job.data["main"]:
                raise Problem("Choose a main photo first.")
            if not job.data["photos"]:
                raise Problem("Add some tile photos first.")
            if settings != job.data["settings"]:
                job.data["settings"] = settings
                job.changed()
            maker.start(job, kind)
            return describe(job), 202

    @app.post("/jobs/<job_id>/stop")
    def stop_making(job_id):
        job = find_job(job_id)
        if job.making:
            job.making.stop()
        return describe(job)

    # Files are found by numbers and fixed names, never by a name from the browser.
    @app.get("/jobs/<job_id>/thumbnails/<int:number>")
    def thumbnail(job_id, number):
        """Number 0 is the main photo."""
        job = find_job(job_id)
        if number and number not in [photo["number"] for photo in job.data["photos"]]:
            raise Problem("That photo is not here.", 404)
        return send(job.path("small", f"photo_{number:03d}.jpg" if number else "main.jpg"))

    @app.get("/jobs/<job_id>/made/<name>")
    def made_file(job_id, name):
        job = find_job(job_id)
        if name not in MADE_FILES or not job.data[MADE_FILES[name]]:
            raise Problem("That file is not ready.", 404)
        return send(job.path("made", name), download_name=f"mosaic{os.path.splitext(name)[1]}",
                    as_attachment="download" in request.args)

    def send(path, **options):
        try:
            return send_file(path, **options)
        except OSError:
            raise Problem("That picture is not here.", 404)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs-dir", default=os.path.join(tempfile.gettempdir(), "mosaica_jobs"),
                        help="Folder for the uploaded photos and everything made from them (default: %(default)s)")
    parser.add_argument("--delete-after", type=float, default=24, metavar="HOURS",
                        help="Delete a mosaic and its photos this long after the last change (default: %(default)s)")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    if not 0.01 <= args.delete_after <= 24 * 365:
        parser.error("--delete-after must be from 0.01 to 8760 hours")

    print(f"[web] photos are kept in {os.path.abspath(args.jobs_dir)}, and deleted {args.delete_after:g} hours "
          "after the last change")
    # 127.0.0.1 means "this computer only", and is deliberately not an option.
    create_app(args.jobs_dir, args.delete_after).run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
