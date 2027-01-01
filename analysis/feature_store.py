"""
Compute CNN features for the fixed targets ONCE and keep them on disk.

On a laptop CPU the CNN handles only a handful of cells per second, and the
experiments reuse the same cells dozens of times with different matching
settings. So we run the network once per cell, save the results, and let the
experiments look them up.

One pass through ResNet-18 already visits layer1, layer2, layer3 and layer4
in order, so all four can be saved for the price of one. Each layer's output
is a stack of small feature maps; averaging every map down to one number
("average pooling") turns it into a plain vector.

    python -m mosaica.analysis.feature_store codebook tree_road lake
"""

import argparse
import hashlib
import os
import time

import numpy as np
from PIL import Image

from mosaica.analysis.targets import CACHE_DIR, PHOTOS_DIR, RESULTS_DIR, TARGETS, codebook_without, target_path
from mosaica.codebook import cache
from mosaica.codebook.crops import crops_key
from mosaica.codebook.loader import load_codebook
from mosaica.codebook.scanner import find_images, folder_signature
from mosaica.core import grid
from mosaica.matching.base import FeatureExtractor

LAYERS = ["layer1", "layer2", "layer3", "layer4"]
INPUT_SIZES = [224, 64]
CELL = 16


def pixel_key(image):
    """A short fingerprint of an image's exact pixels, used to look it up."""
    return hashlib.sha1(image.tobytes()).hexdigest()


def images_for(name):
    if name == "codebook":
        return load_codebook(PHOTOS_DIR, CELL, CELL, cache_dir=CACHE_DIR).tiles
    target = Image.open(target_path(name)).convert("RGB")
    return [grid.crop_cell(target, c) for c in grid.iter_cells(target.width, target.height, CELL, CELL)]


def store_path(name, input_size):
    return os.path.join(RESULTS_DIR, "features", f"{name}_{input_size}.npz")


def compute(name, input_size, model, batch_size=16):
    """Run ResNet-18 on every image and save the pooled output of each layer."""
    import torch
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize(round(input_size * 256 / 224)),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    images = images_for(name)
    collected = {layer: [] for layer in LAYERS}

    start = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            x = torch.stack([transform(img) for img in images[i:i + batch_size]])
            x = x.to(memory_format=torch.channels_last)
            x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
            for layer in LAYERS:
                x = getattr(model, layer)(x)
                collected[layer].append(x.mean(dim=(2, 3)).numpy())

    arrays = {layer: np.concatenate(parts).astype(np.float32) for layer, parts in collected.items()}
    os.makedirs(os.path.join(RESULTS_DIR, "features"), exist_ok=True)
    np.savez(store_path(name, input_size), keys=np.array([pixel_key(img) for img in images]), **arrays)
    print(f"{name} @ {input_size}px: {len(images)} images in {time.perf_counter() - start:.0f}s", flush=True)


class StoredFeatureExtractor(FeatureExtractor):
    """Stands in for EmbeddingFeatureExtractor, but looks features up instead of computing them."""

    def __init__(self, target_name, layer="layer4", input_size=224):
        self.features = {}
        for name in ("codebook", target_name):
            data = np.load(store_path(name, input_size))
            vectors = data[layer]
            lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
            lengths[lengths == 0] = 1
            self.features.update(zip(data["keys"].tolist(), vectors / lengths))

    def extract_batch(self, images):
        return np.array([self.features[pixel_key(image)] for image in images])


def fill_pipeline_cache():
    """
    Save the codebook features where the normal pipeline looks for them, for
    each leave-one-out codebook, so it does not recompute the same 200 tiles
    once per target.
    """
    data = np.load(store_path("codebook", 224))
    vectors = data["layer4"] / np.linalg.norm(data["layer4"], axis=1, keepdims=True)
    names = [os.path.basename(p) for p in find_images(PHOTOS_DIR)]
    for target, file_name in TARGETS.items():
        keep = [i for i, name in enumerate(names) if name != file_name]
        key = (f"embeddings_{folder_signature(codebook_without(target))}_{CELL}x{CELL}_resnet18_layer4_224px"
               f"_{crops_key(crops=1, shape=1.0, use_faces=False)}")
        cache.save(CACHE_DIR, key, vectors[keep])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", choices=["codebook"] + list(TARGETS))
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for this process")
    args = parser.parse_args()

    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    if args.threads:
        torch.set_num_threads(args.threads)
    model = resnet18(weights=ResNet18_Weights.DEFAULT).eval().to(memory_format=torch.channels_last)

    for name in args.names:
        for input_size in INPUT_SIZES:
            if not os.path.exists(store_path(name, input_size)):
                compute(name, input_size, model)
        if name == "codebook":
            fill_pipeline_cache()


if __name__ == "__main__":
    main()
