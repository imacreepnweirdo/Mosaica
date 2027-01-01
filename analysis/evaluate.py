"""
Make mosaics of the fixed targets with named settings, score them, and keep
every score in one results table.

    python -m mosaica.analysis.evaluate color embedding hybrid
    python -m mosaica.analysis.evaluate --table

Images go to results/<setting>/, scores to results/scores/<setting>.json and
the table to results/table.md. CNN features come from feature_store.py, so
run that first.
"""

import argparse
import contextlib
import io
import json
import os

import numpy as np
from PIL import Image

from mosaica.analysis.feature_store import StoredFeatureExtractor
from mosaica.analysis.metrics import picture_scores, repeat_scores, tile_change
from mosaica.analysis.targets import CACHE_DIR, RESULTS_DIR, TARGETS, codebook_without, target_path
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_config

SCORES_DIR = os.path.join(RESULTS_DIR, "scores")
CELL = 16

# Options that came later. All settings below were measured without them.
BEFORE_FAMILY_OPTIONS = {"crops": 1, "use_faces": False, "tiles_across": None, "overlay": 0.0, "fill_order": "rows",
                         "every_photo": False}

# The original look, written out in full so that changing the defaults in
# MosaicConfig can never silently change what these names mean.
OLD = {**BEFORE_FAMILY_OPTIONS,
       "color_space": "rgb", "avoid_radius": 0, "avoid_repeat_within": 6, "variety": 0.0, "color_shift": 0.0,
       "embedding_layer": "layer4", "embedding_input_size": 224}

# name -> the MosaicConfig options to use
SETTINGS = {
    # Baseline (with the batching fix)
    "color": {**OLD, "matcher": "color"},
    "embedding": {**OLD, "matcher": "embedding"},
    "hybrid": {**OLD, "matcher": "hybrid", "variance_threshold": 3000.0},

    # One change at a time
    "color_radius": {**OLD, "matcher": "color", "avoid_radius": 2},
    "color_lab": {**OLD, "matcher": "color", "color_space": "lab"},
    "color_variety25": {**OLD, "matcher": "color", "variety": 0.25},
    "color_shift30": {**OLD, "matcher": "color", "color_shift": 0.3},
    "color_shift50": {**OLD, "matcher": "color", "color_shift": 0.5},

    # Combined
    "radius_lab": {**OLD, "matcher": "color", "avoid_radius": 2, "color_space": "lab"},
    "radius_lab_variety10": {**OLD, "matcher": "color", "avoid_radius": 2, "color_space": "lab", "variety": 0.1},
    "radius_lab_variety25": {**OLD, "matcher": "color", "avoid_radius": 2, "color_space": "lab", "variety": 0.25},
    "radius_rgb_variety10_shift30": {**OLD, "matcher": "color", "avoid_radius": 2, "variety": 0.1, "color_shift": 0.3},
    "radius_lab_variety10_shift30": {**OLD, "matcher": "color", "avoid_radius": 2, "color_space": "lab",
                                     "variety": 0.1, "color_shift": 0.3},
    "radius_lab_variety10_shift50": {**OLD, "matcher": "color", "avoid_radius": 2, "color_space": "lab",
                                     "variety": 0.1, "color_shift": 0.5},
}

# The best color-only setting of this table; everything below changes only the matcher.
NEW = {**BEFORE_FAMILY_OPTIONS, "avoid_radius": 2, "color_space": "lab", "variety": 0.1, "color_shift": 0.3}

for _matcher in ("embedding", "hybrid"):
    for _size in (224, 64):
        for _layer in ("layer1", "layer2", "layer3", "layer4"):
            SETTINGS[f"new_{_matcher}_{_layer}_{_size}"] = {
                **NEW, "matcher": _matcher, "variance_threshold": 3000.0,
                "embedding_layer": _layer, "embedding_input_size": _size}

for _percentile in (70, 85, 95):
    SETTINGS[f"new_hybrid_percentile{_percentile}"] = {
        **NEW, "matcher": "hybrid", "variance_percentile": _percentile,
        "embedding_layer": "layer1", "embedding_input_size": 64}


def score_target(setting, name):
    """Make one mosaic and return its scores."""
    out_dir = os.path.join(RESULTS_DIR, setting)
    os.makedirs(out_dir, exist_ok=True)

    config = MosaicConfig(mode="photo", target_path=target_path(name),
                          output_path=os.path.join(out_dir, f"{name}.png"),
                          tile_width=CELL, tile_height=CELL,
                          codebook_dir=codebook_without(name), cache_dir=CACHE_DIR, **SETTINGS[setting])

    extractor = None
    if config.matcher != "color":
        extractor = StoredFeatureExtractor(name, config.embedding_layer, config.embedding_input_size)

    with contextlib.redirect_stdout(io.StringIO()):  # hide the progress messages
        renderer = build_renderer(config, embedding_extractor=extractor)
        output = run_config(config, renderer)

    # Compare at the target's size, even when the tiles were drawn bigger.
    columns, rows = output.width // config.output_tile_size[0], output.height // config.output_tile_size[1]
    size = (columns * CELL, rows * CELL)
    mosaic = np.asarray(output if output.size == size else output.resize(size, Image.BOX))
    target = np.asarray(Image.open(config.target_path).convert("RGB").crop((0, 0) + size))
    tile_grid = renderer.tile_grid()

    scores = picture_scores(target, mosaic, CELL)
    scores.update(repeat_scores(renderer.photo_grid()))
    scores.update(tile_change(np.asarray(output), untouched_mosaic(renderer, tile_grid)))
    return scores


def untouched_mosaic(renderer, tile_grid):
    """The same mosaic, but built from the tiles' original colors."""
    tiles = np.stack([np.asarray(tile) for tile in renderer.tiles])
    rows = [np.concatenate(list(tiles[row]), axis=1) for row in tile_grid]
    return np.concatenate(rows, axis=0)


def write_table():
    """Average each setting over all targets and write one markdown table."""
    lines, columns = [], None
    for setting in SETTINGS:
        path = os.path.join(SCORES_DIR, f"{setting}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            per_target = json.load(f)
        if columns is None:
            columns = list(next(iter(per_target.values())))
            lines += ["| setting | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
        averages = [np.mean([scores[c] for scores in per_target.values()]) for c in columns]
        cells = [f"{v:.3f}" if c in ("structure", "detail") else f"{v:.1f}" for c, v in zip(columns, averages)]
        lines.append(f"| {setting} | " + " | ".join(cells) + " |")

    table = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "table.md"), "w") as f:
        f.write(table + "\n")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("settings", nargs="*", help=f"any of: {', '.join(SETTINGS)}")
    parser.add_argument("--table", action="store_true", help="only rebuild the table")
    args = parser.parse_args()

    unknown = [s for s in args.settings if s not in SETTINGS]
    if unknown:
        parser.error(f"unknown setting(s): {', '.join(unknown)}")

    os.makedirs(SCORES_DIR, exist_ok=True)
    if not args.table:
        for setting in args.settings or SETTINGS:
            scores = {name: score_target(setting, name) for name in TARGETS}
            with open(os.path.join(SCORES_DIR, f"{setting}.json"), "w") as f:
                json.dump(scores, f, indent=1)
    print(write_table())


if __name__ == "__main__":
    main()
