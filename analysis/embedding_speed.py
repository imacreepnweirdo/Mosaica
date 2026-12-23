"""
Measure how many cells per second each ResNet-18 layer and input size handles,
and check that the stored features equal what the real model computes.

    python -m mosaica.analysis.embedding_speed
"""

import time

import numpy as np

from mosaica.analysis.feature_store import INPUT_SIZES, LAYERS, images_for, store_path
from mosaica.models.pretrained_embedding import PretrainedEmbeddingModel

COUNT = {224: 32, 64: 96}  # cells to time; the slow size needs fewer


def main():
    cells = images_for("robin")
    for input_size in INPUT_SIZES:
        stored = np.load(store_path("robin", input_size))
        for layer in LAYERS:
            model = PretrainedEmbeddingModel(device="cpu", layer=layer, input_size=input_size)
            count = COUNT[input_size]
            model.embed_batch(cells[:8])  # warm up

            seconds = []
            for start in (0, count):  # time two separate groups and keep the faster one
                begin = time.perf_counter()
                features = model.embed_batch(cells[start:start + count])
                seconds.append(time.perf_counter() - begin)

            difference = np.abs(features - stored[layer][count:2 * count]).max() / np.abs(features).max()
            print(f"{layer} @ {input_size}px: {count / min(seconds):6.1f} cells/s   "
                  f"largest difference from stored: {difference:.1e}", flush=True)


if __name__ == "__main__":
    main()
