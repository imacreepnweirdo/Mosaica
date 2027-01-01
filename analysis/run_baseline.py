"""
Run the real pipeline, with its current defaults, on the fixed targets and
record how long it takes.

    python -m mosaica.analysis.run_baseline --label before --matchers color hybrid

Images go to results/<label>/, timings to results/<label>/timings_*.json.
"""

import argparse
import json
import os
import time

from mosaica.analysis.targets import CACHE_DIR, RESULTS_DIR, TARGETS, codebook_without, target_path
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import DEFAULT_BATCH_SIZE, run_config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="Name of the results subfolder")
    parser.add_argument("--matchers", nargs="+", default=["color", "embedding", "hybrid"])
    parser.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    out_dir = os.path.join(RESULTS_DIR, args.label)
    os.makedirs(out_dir, exist_ok=True)

    for matcher in args.matchers:
        for name in args.targets:
            output = os.path.join(out_dir, f"{name}_{matcher}.png")
            config = MosaicConfig(mode="photo", target_path=target_path(name), output_path=output,
                                  codebook_dir=codebook_without(name), matcher=matcher, cache_dir=CACHE_DIR)

            start = time.perf_counter()
            renderer = build_renderer(config)
            fitted = time.perf_counter()
            image = run_config(config, renderer, batch_size=args.batch_size)
            done = time.perf_counter()

            timing = {
                "target": name,
                "matcher": matcher,
                "cells": (image.width // 16) * (image.height // 16),
                "setup_seconds": round(fitted - start, 2),
                "render_seconds": round(done - fitted, 2),
                "batch_size": args.batch_size,
            }
            with open(os.path.join(out_dir, f"timings_{matcher}_{name}.json"), "w") as f:
                json.dump(timing, f)
            print(timing, flush=True)


if __name__ == "__main__":
    main()
