"""
One private folder per job. Everything about a customer is inside it, so
deleting the folder deletes it all:

    job_<random>/
        job.json      what the page knows: names, order, stars, settings
        photos.json   the same order and stars, as the photo list the pipeline reads
        main.jpg      the main photo
        photos/       the originals, renamed to photo_001.jpg, photo_002.heic, ...
        small/        thumbnails
        cache/        tiles and faces
        made/         the preview and the print files

Names from the customer are only ever shown, never used as a path.
"""

import json
import os
import re
import secrets
import shutil
import threading
import time

MB = 1024 * 1024
MAX_PHOTOS = 200
MAX_FILE_MB = 50
MAX_JOB_MB = 2_000  # the uploads of one job
MAX_TOTAL_MB = 8_000  # everything in all job folders together
KEEP_FREE_MB = 1_000  # space on the disk that must stay free
MAX_JOBS = 20

FOLDER_NAME = re.compile(r"job_([0-9a-f]{32})")  # nothing else is ever deleted
SUBFOLDERS = ("photos", "small", "cache", "made")


class LimitError(ValueError):
    """Too much. The message is written for the customer."""


class Job:
    def __init__(self, job_id, folder, data=None):
        self.id = job_id
        self.folder = folder
        self.data = data or {"main": None, "photos": [], "skipped": [], "next_number": 1, "sorted_by_hand": False,
                             "version": 0, "settings": {}, "preview": None, "print": None}
        self.lock = threading.RLock()  # held while files in the folder are changed
        self.deleted = False
        self.incoming = {}  # uploads that are on their way: key -> (bytes, is it a tile photo)
        self.making = None  # what is being made now; see web/maker.py

    def path(self, *parts):
        return os.path.join(self.folder, *parts)

    def save(self):
        """Also restarts the clock for the automatic deletion."""
        listed = [{"file": photo["file"], "starred": photo["starred"]} for photo in self.data["photos"]]
        for name, content in (("photos.json", listed), ("job.json", self.data)):
            with open(self.path(name + ".new"), "w", encoding="utf-8") as f:
                json.dump(content, f)
            os.replace(self.path(name + ".new"), self.path(name))  # so a crash never leaves half a file

    def changed(self):
        """The photos or settings changed, so what was made before is out of date."""
        self.data["version"] += 1
        self.save()


class JobStore:
    def __init__(self, folder, delete_after_hours=24.0):
        self.folder = os.path.abspath(folder)
        self.delete_after = delete_after_hours * 3600
        self.jobs = {}
        self.lock = threading.Lock()
        os.makedirs(self.folder, mode=0o700, exist_ok=True)

    def create(self):
        with self.lock:
            if len(self._folders()) >= MAX_JOBS:
                raise LimitError(f"There are already {MAX_JOBS} mosaics on this computer. Delete one first.")
            job_id = secrets.token_hex(16)
            job = Job(job_id, os.path.join(self.folder, f"job_{job_id}"))
            for name in SUBFOLDERS:
                os.makedirs(job.path(name), mode=0o700)
            job.save()
            self.jobs[job_id] = job
            return job

    def get(self, job_id):
        """The Job, also if it was made before a restart. None if there is none."""
        folder = os.path.join(self.folder, f"job_{job_id}")
        if not FOLDER_NAME.fullmatch(os.path.basename(folder)) or os.path.dirname(folder) != self.folder:
            return None
        with self.lock:
            if job_id not in self.jobs:
                if self.time_left(folder) <= 0:
                    return None  # clean() will delete it
                try:
                    with open(os.path.join(folder, "job.json"), encoding="utf-8") as f:
                        self.jobs[job_id] = Job(job_id, folder, json.load(f))
                except (OSError, ValueError):
                    return None
            return self.jobs[job_id]

    def _folders(self):
        return [entry.path for entry in os.scandir(self.folder)
                if FOLDER_NAME.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False)]

    def time_left(self, folder):
        """Seconds until this folder is deleted. Counted from the last change by the customer."""
        try:
            return os.path.getmtime(os.path.join(folder, "job.json")) + self.delete_after - time.time()
        except OSError:
            pass
        try:  # without job.json it is half made or half deleted
            return os.path.getmtime(folder) + 60 - time.time()
        except OSError:
            return 0

    def delete(self, job):
        """Stops what the job is doing and deletes its folder. Returns False if something is still in use."""
        job.deleted = True
        making = job.making
        if making:
            making.stop()
        with job.lock:
            gone = remove_folder(job.folder)
        with self.lock:
            self.jobs.pop(job.id, None)
        return gone

    def clean(self):
        """Deletes every job whose time is over, and what a crash left behind."""
        for folder in self._folders():
            job = self.jobs.get(os.path.basename(folder)[len("job_"):])
            busy = job and (job.incoming or (job.making and not job.making.finished))
            if self.time_left(folder) <= 0 and not busy:
                if job:
                    self.delete(job)
                else:
                    remove_folder(folder)

    def keep_cleaning(self):
        """Cleans now, and then again every minute in the background."""
        def loop():
            while True:
                time.sleep(min(60, max(1, self.delete_after / 4)))
                try:
                    self.clean()
                except OSError as error:
                    print(f"[web] cleaning up will be tried again: {error}")
        self.clean()
        threading.Thread(target=loop, daemon=True).start()

    def reserve(self, job, size, is_tile):
        """Checks all the limits for an upload of `size` bytes. Returns a key for job.incoming."""
        if size > MAX_FILE_MB * MB:
            raise LimitError(f"the file is over {MAX_FILE_MB} MB")
        with self.lock:
            if is_tile:
                coming = sum(tile for _, tile in job.incoming.values())
                if len(job.data["photos"]) + coming >= MAX_PHOTOS:
                    raise LimitError(f"there are already {MAX_PHOTOS} photos, the most for one mosaic")
            coming = sum(other for each in self.jobs.values() for other, _ in each.incoming.values())
            own = sum(other for other, _ in job.incoming.values())
            if folder_size(job.path("photos")) + own + size > MAX_JOB_MB * MB:
                raise LimitError(f"the photos of one mosaic can be {MAX_JOB_MB} MB together")
            if sum(map(folder_size, self._folders())) + coming + size > MAX_TOTAL_MB * MB:
                raise LimitError("the space for all mosaics on this computer is full. Delete an older one")
            if shutil.disk_usage(self.folder).free - coming - size < KEEP_FREE_MB * MB:
                raise LimitError("the disk of this computer is almost full")
            key = secrets.token_hex(8)
            job.incoming[key] = (size, is_tile)
            return key


def folder_size(folder):
    """In bytes. Files that disappear while we count are left out."""
    total = 0
    for path, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(path, name))
            except OSError:
                pass
    return total


def remove_folder(folder, seconds=5):
    """
    Deletes a job folder. Windows refuses while a file in it is open, for example
    during a download, so try for a while. Returns True if it is gone.
    """
    try:
        os.remove(os.path.join(folder, "job.json"))  # first: whatever stays behind is then deleted by clean()
    except OSError:
        pass
    end = time.time() + seconds
    while True:
        shutil.rmtree(folder, ignore_errors=True)
        if not os.path.exists(folder):
            return True
        if time.time() > end:
            return False
        time.sleep(0.2)
