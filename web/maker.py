"""Runs make.py for one job after another, because this computer can only handle one at a time."""

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

import mosaica
from mosaica.web.photos import forget_tiles

LONGEST_MINUTES = 60
PARENT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(mosaica.__file__)))


class Making:
    """One preview or print that is waiting, running or finished."""

    def __init__(self, kind):
        self.kind = kind
        self.state = "waiting"  # then "running", and last "done", "failed" or "stopped"
        self.stage, self.percent, self.error = "", 0, None
        self.process = None
        self.lock = threading.Lock()

    @property
    def finished(self):
        return self.state in ("done", "failed", "stopped")

    def stop(self):
        with self.lock:
            if not self.finished:
                self.state = "stopped"
                if self.process:
                    self.process.kill()
        if self.process:
            try:
                self.process.stdin.close()  # also ends it, see stop_with_server() in make.py
            except OSError:
                pass  # it has already ended
            self.process.wait()

    def describe(self):
        return {"kind": self.kind, "state": self.state, "stage": self.stage, "percent": self.percent,
                "error": self.error}


class Maker:
    def __init__(self):
        self.waiting = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    def start(self, job, kind):
        """Call with job.lock held."""
        for name in os.listdir(job.path("made")):
            if name.startswith((kind, "photo") if kind == "preview" else kind):
                os.remove(job.path("made", name))
        job.data[kind] = None
        job.save()
        job.making = Making(kind)
        self.waiting.put((job, job.making))

    def _work(self):
        while True:
            job, making = self.waiting.get()
            try:
                self._run(job, making)
            except Exception as error:
                print(f"[web] making failed: {error!r}", file=sys.stderr)
                if not making.finished:
                    making.error, making.state = "Something went wrong. The server window shows the details", "failed"

    def _run(self, job, making):
        with making.lock:
            if making.finished:  # stopped while it was waiting
                return
            version = job.data["version"]
            order = {"main": job.data["main"]["file"], "settings": job.data["settings"]}
            paths = os.pathsep.join(filter(None, [PARENT_FOLDER, os.environ.get("PYTHONPATH")]))
            process = making.process = subprocess.Popen(
                [sys.executable, "-m", "mosaica.web.make", job.folder, making.kind],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", env={**os.environ, "PYTHONPATH": paths})
            making.state = "running"
        too_long = threading.Timer(60 * LONGEST_MINUTES, process.kill)
        too_long.daemon = True
        too_long.start()
        result = None
        try:
            process.stdin.write(json.dumps(order) + "\n")
            process.stdin.flush()
            for line in process.stdout:
                news = json.loads(line)
                result = news.get("result", result)
                making.error = news.get("error")
                making.stage = news.get("stage", making.stage)
                making.percent = news.get("percent", making.percent)
        except (OSError, ValueError):
            pass  # it was stopped; see below
        process.wait()
        too_long.cancel()

        with job.lock:
            if making.state == "stopped":
                if not job.deleted:
                    forget_tiles(job)  # a file may be half written
                return
            if result is None:
                making.error = self._with_names(job, making.error or "Making it stopped unexpectedly. Perhaps there "
                                                "was not enough memory: close other programs and try again")
                making.state = "failed"
                return
            for key in ("notes", "warnings"):
                result[key] = [self._with_names(job, text) for text in result[key]]
            job.data[making.kind] = {**result, "version": version, "made_at": time.time()}
            job.save()
            making.state = "done"

    @staticmethod
    def _with_names(job, text):
        """Messages from the pipeline, with the customer's own file names and without command line flags."""
        names = {photo["file"]: photo["name"] for photo in job.data["photos"]}
        text = re.sub(r"photo_\d+\.\w+", lambda found: names.get(found[0], found[0]), text)
        text = text.replace("--tiles-across", "tiles across").replace("--dpi", "a DPI of")
        return text[:1].upper() + text[1:]
