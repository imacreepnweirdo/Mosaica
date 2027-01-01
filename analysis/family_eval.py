"""
Make and score mosaics of the 8 family targets from the customer's 50 photos.

    python -m mosaica.analysis.family_eval                  # everything, slow; can be stopped and resumed
    python -m mosaica.analysis.family_eval --targets baby   # only some targets
    python -m mosaica.analysis.family_eval --table          # only show what has been scored

Scores go to results/family/scores/<target>.json. Every mosaic is drawn 1200
pixels wide, whatever the grid, and scored at 600, so grids can be compared.
"""

import argparse
import contextlib
import io
import json
import os
from dataclasses import dataclass, replace
from typing import Union

import numpy as np
from PIL import Image

from mosaica.analysis.family_targets import FAMILY_TARGETS, customer_folder, photo_path
from mosaica.analysis.metrics import face_structure, repeat_pattern, repeat_scores, tile_change, width_scores
from mosaica.analysis.targets import CACHE_DIR, RESULTS_DIR
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.overlay import add_overlay
from mosaica.core.photo import open_photo
from mosaica.core.grid import Cell
from mosaica.core.pipeline import paste_tile, run_config
from mosaica.faces.grid_plan import plan_grid

FAMILY_DIR = os.path.join(RESULTS_DIR, "family")
SCORES_DIR = os.path.join(FAMILY_DIR, "scores")
CELL = 16
DRAWN_WIDTH = 1200
SCORED_WIDTH = 600

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_boxes.json")) as f:
    FACE_BOXES = json.load(f)  # target -> person -> box, marked by hand


@dataclass(frozen=True)
class Setting:
    """
    The options being compared. An option that is not given has the value that
    was the default before these measurements, at 60 tiles across.

    across: None is how the grid was chosen back then, one tile for every 16
        pixels, so it depends on how large the photo happens to be. "auto"
        chooses it from the faces.
    """

    crops: int = 1
    across: Union[int, str, None] = 60
    shift: float = 0.3
    overlay: float = 0.0
    fill_order: str = "rows"
    faces: bool = False  # crops that do not cut through faces
    split: bool = False  # small tiles on small faces
    every_photo: bool = False  # use each photo at least once
    soft_order: float = 0.0  # early photos to the left, late ones to the right

    def __str__(self):
        across = {None: "grid from photo size", "auto": "grid from faces"}.get(self.across, f"{self.across} across")
        return (f"crops {self.crops}, {across}, shift {self.shift:g}, overlay {self.overlay:g}"
                + (", random order" if self.fill_order == "random" else "")
                + (", face-safe crops" if self.faces else "")
                + (", small tiles on faces" if self.split else "")
                + (", every photo" if self.every_photo else "")
                + (f", soft order {self.soft_order:g}" if self.soft_order else ""))


# The defaults, and the same with the grid chosen from the faces
HUNDRED = Setting(crops=7, across=100, shift=0.45, overlay=0.2, fill_order="random", faces=True)
AUTO = replace(HUNDRED, across="auto", split=True)

# Using every photo, and the soft order at three strengths. Measured on three targets only.
EVERY_PHOTO = replace(AUTO, every_photo=True)
SOFT_ORDERS = [replace(EVERY_PHOTO, soft_order=strength) for strength in (0.25, 0.5, 1)]
TARGETS_FOR_ORDER = ("old_man", "wedding_couple", "family_of_three")

# In these targets auto puts small tiles on the faces. So they are also made without, and with a finer grid.
SMALL_FACES = ("family_bench", "graduation_group")
GRIDS_FOR_SMALL_FACES = [HUNDRED, replace(HUNDRED, across=120), replace(HUNDRED, across=170), AUTO]


def all_settings():
    """Every setting to measure. One with an overlay needs its partner without one in the list too."""
    settings = [Setting(across=None)]  # "before"
    # One change at a time, starting from the old defaults at 60 across
    settings += [Setting(), Setting(crops=7), Setting(across=40), Setting(across=80), Setting(across=100),
                Setting(shift=0.45), Setting(shift=0.6),
                Setting(overlay=0.1), Setting(overlay=0.2), Setting(overlay=0.3), Setting(fill_order="random")]
    # Combined: does each part still help next to the others?
    settings += [Setting(crops=7, across=40), Setting(crops=7, across=40, shift=0.6),
                 Setting(crops=7, across=40, shift=0.6, overlay=0.2),
                 Setting(crops=7, across=60, shift=0.6), Setting(crops=7, across=60, shift=0.6, overlay=0.2),
                 Setting(crops=1, across=80, shift=0.6), Setting(crops=1, across=80, shift=0.6, overlay=0.2)]
    # Every mix of color shift and overlay on the two finest grids
    settings += [Setting(7, across, shift, overlay)
                 for across in (80, 100) for shift in (0.3, 0.45, 0.6) for overlay in (0, 0.1, 0.2, 0.3)]
    # Random order, on its own and with the mixes that looked best
    settings += [Setting(crops=7, fill_order="random"), Setting(crops=7, across=80, fill_order="random")]
    settings += [Setting(7, across, shift, overlay, "random")
                 for across in (80, 100) for shift in (0.45, 0.6) for overlay in (0, 0.1, 0.2)]
    settings += [replace(setting, overlay=overlay) for setting in (HUNDRED, AUTO) for overlay in (0, 0.2)]
    return settings


class Replay:
    """Stands in for a matcher and gives back tiles chosen earlier. Color shift does not affect the choice."""

    def __init__(self, tile_at):
        self.tile_at = tile_at

    def prepare(self, region_images):
        pass

    def query_batch(self, region_images, positions):
        return [self.tile_at[position] for position in positions]


def make_mosaic(name, setting, drawn_width=DRAWN_WIDTH, tile_at=None):
    """
    The real pipeline, without the overlay. Returns (mosaic, renderer).

    tile_at: reuse the tiles of an earlier renderer instead of matching again.
    """
    config = MosaicConfig(
        mode="photo", target_path=photo_path(FAMILY_TARGETS[name]),
        output_path=os.path.join(FAMILY_DIR, f"last_{name}.png"), tile_width=CELL, tile_height=CELL,
        tiles_across=setting.across, larger_tiles=True,  # "auto" was measured with its old limit of 60
        split_faces=setting.split, codebook_dir=customer_folder(name),
        cache_dir=CACHE_DIR,
        crops=setting.crops, use_faces=setting.faces, color_shift=setting.shift, fill_order=setting.fill_order,
        every_photo=setting.every_photo, soft_order=setting.soft_order,
        overlay=0)  # evaluate() adds it later, to score the same tiles with several overlays
    config, _ = plan_grid(config)  # turns "auto" into a number
    config.output_tile_width = drawn_width // config.tiles_across if config.tiles_across else CELL
    with contextlib.redirect_stdout(io.StringIO()):  # hide the progress messages
        renderer = build_renderer(config)
        if tile_at is not None:
            renderer.matcher = Replay(tile_at)
        mosaic = run_config(config, renderer)
    return mosaic, renderer


def score(mosaic, renderer, photo, boxes):
    """mosaic: the finished picture. photo: the part of the target that it shows. Both are images."""
    size = (SCORED_WIDTH, SCORED_WIDTH * mosaic.height // mosaic.width)
    small = np.asarray(mosaic.resize(size, Image.BOX), dtype=float)
    target = np.asarray(photo.resize(size, Image.LANCZOS), dtype=float)
    scores = width_scores(target, small)

    faces = {person: face_structure(target, small, box) for person, box in boxes.items()}
    scores["face_structure"] = float(np.mean(list(faces.values())))

    # The same tiles in the same places, untouched. Every second pixel is enough for an average.
    untouched = Image.new("RGB", mosaic.size)
    for (column, row, *part), tile in renderer.tile_at.items():
        paste_tile(untouched, renderer.tiles[tile], Cell(column, row, 0, 0, 0, 0, *part), renderer.tiles[tile].size)
    scores.update(tile_change(np.asarray(mosaic)[::2, ::2], np.asarray(untouched)[::2, ::2]))

    photos = renderer.photo_grid()
    if any(len(position) == 3 for position in renderer.tile_at):
        photos = photos[::2, ::2]  # one number per cell: a cell with four small tiles counts as its first one
    scores.update(repeat_scores(photos))
    scores.update(repeat_pattern(photos))
    # How well do the columns follow the order of the photos? 0 = not at all, 1 = perfectly.
    order = renderer.photo_order or sorted(range(len(renderer.photos)))
    place = np.argsort(order)[photos]
    columns = np.broadcast_to(np.arange(photos.shape[1]), photos.shape)
    scores["follows_order"] = float(np.corrcoef(place.ravel(), columns.ravel())[0, 1])
    counts = [count for _, count in renderer.photo_counts()]
    scores["photos_used"] = sum(count > 0 for count in counts)
    scores["top_photo"] = 100 * counts[0] / sum(counts)
    return {"scores": scores, "faces": faces}


def evaluate(name, settings):
    path = os.path.join(SCORES_DIR, f"{name}.json")
    results = {}
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
    photo = open_photo(photo_path(FAMILY_TARGETS[name]))

    chosen = {}  # (crops, across, fill order, faces, ...) -> tiles, to match only once per grid
    for setting in settings:
        if str(setting) in results or setting.overlay != 0:
            continue
        grid = (setting.crops, setting.across, setting.fill_order, setting.faces, setting.split,
                setting.every_photo, setting.soft_order)
        mosaic, renderer = make_mosaic(name, setting, tile_at=chosen.get(grid))
        chosen[grid] = renderer.tile_at
        # Without a fixed grid, leftover pixels at the edges are not in the mosaic.
        shown = photo if setting.across else photo.crop((0, 0, *mosaic.size))

        for with_overlay in settings:  # the same mosaic with every overlay asked for
            if replace(with_overlay, overlay=0) == setting:
                finished = mosaic.copy()
                add_overlay(finished, shown, with_overlay.overlay)
                results[str(with_overlay)] = score(finished, renderer, shown, FACE_BOXES[name])
        with open(path, "w") as f:
            json.dump(results, f, indent=1)
        print(name, setting, flush=True)


def load_scores():
    """target -> setting name -> {"scores": ..., "faces": ...}"""
    loaded = {}
    for name in FAMILY_TARGETS:
        path = os.path.join(SCORES_DIR, f"{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                loaded[name] = json.load(f)
    return loaded


def write_table(settings, names=tuple(FAMILY_TARGETS)):
    """Averages over the targets, as a markdown table."""
    loaded = {name: results for name, results in load_scores().items() if name in names}
    lines = []
    for setting in settings:
        if not loaded or not all(str(setting) in results for results in loaded.values()):
            continue
        rows = [results[str(setting)]["scores"] for results in loaded.values()]
        if not lines:
            columns = list(rows[0])  # the same order for every setting, however it was saved
            lines = ["| setting | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
        averages = {column: np.mean([row[column] for row in rows]) for column in columns}
        cells = [f"{value:.3f}" if "structure" in column else f"{value:.1f}" for column, value in averages.items()]
        lines.append(f"| {setting} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_face_table(overlay):
    """Every face: how many tiles wide it is on each grid, and its structure score there."""
    grids = (40, 60, 80, 100)
    lines = ["| face | part of the width | " + " | ".join(f"{across} across" for across in grids) + " |",
             "|---" * (len(grids) + 2) + "|"]
    for name, results in load_scores().items():
        for person, (left, _, right, _) in FACE_BOXES[name].items():
            cells = []
            for across in grids:
                structure = results[str(Setting(7, across, 0.6, overlay))]["faces"][person]
                cells.append(f"{(right - left) * across:.0f} tiles: {structure:.2f}")
            lines.append(f"| {name}, {person} | {100 * (right - left):.0f}% | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", choices=list(FAMILY_TARGETS), default=list(FAMILY_TARGETS))
    parser.add_argument("--table", action="store_true", help="only show the tables")
    args = parser.parse_args()

    for_small_faces = [replace(setting, overlay=overlay) for setting in GRIDS_FOR_SMALL_FACES for overlay in (0, 0.2)]
    os.makedirs(SCORES_DIR, exist_ok=True)
    if not args.table:
        for name in args.targets:
            evaluate(name, all_settings())
            if name in SMALL_FACES:
                evaluate(name, for_small_faces)
    print(write_table(all_settings()))
    print(f"\nOnly {' and '.join(SMALL_FACES)}:\n")
    print(write_table(for_small_faces, SMALL_FACES))
    for overlay in (0, 0.2):
        print(f"\nFaces: 7 crops, shift 0.6, overlay {overlay:g}. Width in tiles, then structure.\n")
        print(write_face_table(overlay))


if __name__ == "__main__":
    main()
