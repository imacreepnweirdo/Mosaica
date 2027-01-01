"""
Makes one preview or print for the web page, as a program of its own:

    python -m mosaica.web.make <job folder> preview|print

The page's server starts it, see maker.py. Being a separate program, it can be
stopped at once, and if it runs out of memory the page still works.

It reads one line of JSON with the settings, and writes one line of JSON for
every step. The mosaic itself is made by the normal pipeline.
"""

import json
import os
import re
import sys
import threading
import traceback

from PIL import Image

from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.overlay import MAX_OVERLAY
from mosaica.core.pipeline import run_config
from mosaica.faces.detector import can_find_faces
from mosaica.faces.grid_plan import MOST_ACROSS
from mosaica.printing.export import (PrintOptions, check_size, finish_print, free_memory, prepare_preview,
                                     prepare_print, report_sizes, whole_page)
from mosaica.printing.layout import MM_PER_INCH, paper_size

MAX_CELLS = 30_000  # enough for 120 across on paper that is twice as high as wide

# name: (lowest, highest, normal). Percentages are whole numbers, as on the page.
NUMBERS = {
    "overlay": (0, round(100 * MAX_OVERLAY), round(100 * MosaicConfig.overlay)),
    "large_photos": (3, 15, round(MosaicConfig.large_photo_percent)),
    "tiles_across": (20, MOST_ACROSS, 100),  # only used if tiles is "number"
    "color_shift": (0, 100, round(100 * MosaicConfig.color_shift)),
    "variety": (0, 100, round(100 * MosaicConfig.variety)),
    "avoid_radius": (1, 4, MosaicConfig.avoid_radius),
    "soft_order": (0, 100, round(100 * MosaicConfig.soft_order)),
    "dpi": (100, 600, PrintOptions.dpi),
    "bleed": (0, 20, round(PrintOptions.bleed)),
    "border": (0, 50, round(PrintOptions.border)),
}
CHOICES = {  # the first one is normal
    "tiles": ("normal", "larger", "number"),
    "orientation": ("auto", "portrait", "landscape"),
    "fit": ("crop", "border"),
    "matcher": ("color", "hybrid", "embedding"),
}


def default_settings():
    return {"paper": PrintOptions.paper, **{name: normal for name, (_, _, normal) in NUMBERS.items()},
            **{name: choices[0] for name, choices in CHOICES.items()}}


def check_settings(values):
    """Returns all settings, with the normal ones for what is missing. Raises ValueError if something is wrong."""
    settings = default_settings()
    if not isinstance(values, dict) or not set(values) <= set(settings):
        raise ValueError("unknown setting")
    settings.update(values)
    if not isinstance(settings["paper"], str):
        raise ValueError("the print size must be a text")
    paper_size(settings["paper"])
    for name, (low, high, _) in NUMBERS.items():
        if type(settings[name]) is not int or not low <= settings[name] <= high:
            raise ValueError(f"{name.replace('_', ' ')} must be a whole number from {low} to {high}")
    for name, choices in CHOICES.items():
        if settings[name] not in choices:
            raise ValueError(f"{name} must be one of: {', '.join(choices)}")
    return settings


def build_config(folder, main_file, settings, output_name):
    """Returns (MosaicConfig, PrintOptions). Every path is inside the job's folder."""
    config = MosaicConfig(
        "photo", os.path.join(folder, main_file), os.path.join(folder, "made", output_name),
        codebook_dir=os.path.join(folder, "photos"), photo_list=os.path.join(folder, "photos.json"),
        cache_dir=os.path.join(folder, "cache"),
        tiles_across=settings["tiles_across"] if settings["tiles"] == "number" else "auto",
        larger_tiles=settings["tiles"] == "larger", overlay=settings["overlay"] / 100,
        large_photo_percent=settings["large_photos"], color_shift=settings["color_shift"] / 100,
        variety=settings["variety"] / 100, avoid_radius=settings["avoid_radius"],
        soft_order=settings["soft_order"] / 100, matcher=settings["matcher"])
    options = PrintOptions(settings["paper"], settings["orientation"], settings["fit"], settings["bleed"],
                           settings["border"], settings["dpi"])
    return config, options


class Messages:
    """Takes the place of sys.stdout: keeps what the customer should know, and passes on how far it is."""

    def __init__(self, send):
        self.send = send
        self.lines = []

    def write(self, text):
        for line in text.splitlines():
            reading = re.match(r"\[codebook] reading photo (\d+) of (\d+)", line)
            if reading:
                self.send(stage="Cutting tiles from the photos", percent=100 * int(reading[1]) // int(reading[2]))
            elif re.match(r"\[(print|grid|photos)] |\[large] (warning|starred)|  - ", line) \
                    and not re.search("saved ->|preview of the crop", line):
                self.lines.append(re.sub(r"^\[\w+] |^  - ", "", line))

    def flush(self):
        pass

    def sorted(self):
        """Returns (notes, warnings), each message once."""
        lines = list(dict.fromkeys(self.lines))
        warnings = [line.removeprefix("warning: ") for line in lines if line.startswith("warning: ")]
        return [line for line in lines if not line.startswith("warning: ")], warnings


def make(folder, kind, main_file, settings, messages, send):
    """kind: "preview" or "print". Returns what the page shows about the result."""
    config, options = build_config(folder, main_file, settings, f"{kind}.png")
    send(stage="Planning the page", percent=0)
    prepare = prepare_preview if kind == "preview" else prepare_print
    config, photo, layout = prepare(config, options)
    width, height = config.output_size
    cells = round(config.tiles_across ** 2 * height / width)
    if cells > MAX_CELLS:
        raise ValueError(f"this page is so long that it needs {cells} tiles; the most is {MAX_CELLS}. "
                         "Choose another print size or fewer tiles across")

    send(stage="Cutting tiles from the photos", percent=0)
    renderer = build_renderer(config)
    mosaic = run_config(config, renderer, photo=photo, save=False,
                        progress=lambda done, total: send(stage="Placing the tiles", percent=100 * done // total))
    send(stage="Saving", percent=100)
    if kind == "print":
        finish_print(mosaic, config, renderer, photo, layout)
        page = mosaic
    else:
        for message in report_sizes(config, renderer, photo, layout, options.dpi):
            print(f"[print] {message}")
        try:
            real = [round(side * options.dpi / layout.dpi) for side in layout.page_pixels]
            check_size(real, options.dpi, free_memory())
        except ValueError as error:
            print(f"[print] warning: the print file cannot be made now: {error}")
        # Both pictures show the page after cutting, so they can be compared.
        edge = layout.pixels(layout.bleed)
        page = whole_page(mosaic, layout)
        beside = whole_page(photo.resize(mosaic.size, Image.LANCZOS), layout)
        box = edge, edge, page.width - edge, page.height - edge
        page = page.crop(box)
        page.save(os.path.join(folder, "made", "preview.jpg"), quality=90)
        beside.crop(box).save(os.path.join(folder, "made", "photo.jpg"), quality=90)

    if not can_find_faces():
        print("[print] warning: faces cannot be found on this computer, so a face may be cut or have too few tiles")
    notes, warnings = messages.sorted()
    sizes = next((note for note in notes if note.startswith("a normal tile is")), "")
    notes = [note.replace(f"at {layout.dpi} dots per inch", f"at {options.dpi} dots per inch")
             for note in notes if note != sizes]
    return {"sizes": sizes, "notes": notes, "warnings": warnings, "width": page.width, "height": page.height,
            "paper_mm": layout.paper, "tile_mm": round(width / layout.dpi * MM_PER_INCH / config.tiles_across, 2)}


def stop_with_server():
    """The server holds the other end of our input. If it stops or crashes, the input ends, and so do we."""
    sys.stdin.read()
    os._exit(1)


def main():
    folder, kind = sys.argv[1:]
    answers = sys.stdout

    def send(**what):
        answers.write(json.dumps(what) + "\n")
        answers.flush()

    job = json.loads(sys.stdin.readline())
    threading.Thread(target=stop_with_server, daemon=True).start()
    sys.stdout = messages = Messages(send)
    try:
        send(result=make(folder, kind, job["main"], job["settings"], messages, send))
    except MemoryError:
        send(error="There is not enough free memory. Close other programs, or choose a smaller print")
    except ValueError as error:  # written for the customer; PhotoError is one too
        send(error=str(error))
    except Exception:
        traceback.print_exc()
        send(error="Something went wrong. The server window shows the details")
    answers.flush()
    os._exit(0)  # not sys.exit(): the other thread is still waiting for input


if __name__ == "__main__":
    main()
