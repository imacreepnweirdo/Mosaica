"""
Quick end-to-end smoke test — not a full test suite, just enough to catch
"I broke the pipeline" while we iterate. Run directly:

    PYTHONPATH=. python3 mosaica/tests/test_smoke.py
"""

import os
import random
import shutil
import tempfile

import numpy as np
from PIL import Image

from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_mosaic


def make_fixtures(tmp_dir):
    codebook_dir = os.path.join(tmp_dir, "codebook")
    os.makedirs(codebook_dir, exist_ok=True)

    random.seed(0)
    for i in range(20):
        color = tuple(random.randint(0, 255) for _ in range(3))
        Image.new("RGB", (128, 128), color).save(os.path.join(codebook_dir, f"t{i}.png"))

    target_path = os.path.join(tmp_dir, "target.png")
    target = Image.new("RGB", (100, 80))
    px = target.load()
    for x in range(100):
        for y in range(80):
            px[x, y] = (int(255 * x / 100), int(255 * y / 80), 128)
    target.save(target_path)

    return codebook_dir, target_path


def test_color_mode(tmp_dir, target_path):
    output_path = os.path.join(tmp_dir, "out_color.png")
    config = MosaicConfig(mode="color", target_path=target_path, output_path=output_path,
                           tile_width=10, tile_height=10)
    renderer = build_renderer(config)
    run_mosaic(target_path, output_path, renderer, 10, 10)

    assert os.path.exists(output_path)
    out = Image.open(output_path)
    assert out.size == (100, 80)
    print("test_color_mode: OK")


def test_photo_mode(tmp_dir, target_path, codebook_dir):
    output_path = os.path.join(tmp_dir, "out_photo.png")
    cache_dir = os.path.join(tmp_dir, "cache")
    config = MosaicConfig(mode="photo", target_path=target_path, output_path=output_path,
                           tile_width=8, tile_height=8, codebook_dir=codebook_dir,
                           avoid_repeat_within=4, cache_dir=cache_dir)
    renderer = build_renderer(config)
    run_mosaic(target_path, output_path, renderer, 8, 8)

    assert os.path.exists(output_path)
    out = Image.open(output_path)
    assert out.width % 8 == 0 and out.height % 8 == 0
    print("test_photo_mode: OK")

    # second run should hit the cache without error
    renderer2 = build_renderer(config)
    run_mosaic(target_path, os.path.join(tmp_dir, "out_photo2.png"), renderer2, 8, 8)
    print("test_photo_mode (cached): OK")


def _load_pretrained_model_or_skip(test_name):
    """
    Loading the pretrained model requires torch/torchvision to be installed
    AND downloads weights from the network on first use. Either can be
    missing in a sandboxed/offline/minimal environment — treat that as a
    skip, not a failed test, so an unrelated environment gap doesn't hide a
    real regression in the rest of the suite.
    """
    try:
        from mosaica.models.pretrained_embedding import PretrainedEmbeddingModel
        return PretrainedEmbeddingModel()
    except Exception as e:
        print(f"{test_name}: SKIPPED (couldn't load pretrained model: {e})")
        return None


def test_pretrained_embedding_shape(tmp_dir):
    model = _load_pretrained_model_or_skip("test_pretrained_embedding_shape")
    if model is None:
        return

    target_path = os.path.join(tmp_dir, "embedding_target.png")
    img = Image.new("RGB", (64, 64), (12, 34, 56))
    img.save(target_path)

    embedding = model.embed_image(Image.open(target_path).convert("RGB"))

    assert embedding.shape == (512,)
    assert np.isfinite(embedding).all()
    print("test_pretrained_embedding_shape: OK")


def test_photo_mode_embedding(tmp_dir, target_path, codebook_dir):
    model = _load_pretrained_model_or_skip("test_photo_mode_embedding")
    if model is None:
        return

    output_path = os.path.join(tmp_dir, "out_photo_embedding.png")
    cache_dir = os.path.join(tmp_dir, "cache")
    config = MosaicConfig(mode="photo", target_path=target_path, output_path=output_path,
                           tile_width=8, tile_height=8, codebook_dir=codebook_dir,
                           matcher="embedding", avoid_repeat_within=4, cache_dir=cache_dir)
    renderer = build_renderer(config)
    run_mosaic(target_path, output_path, renderer, 8, 8)

    assert os.path.exists(output_path)
    out = Image.open(output_path)
    assert out.width % 8 == 0 and out.height % 8 == 0
    print("test_photo_mode_embedding: OK")

    # second run should hit the feature cache — confirm it's actually used,
    # not just "doesn't crash": the cache file should exist on disk already.
    cache_files_before = set(os.listdir(cache_dir))
    renderer2 = build_renderer(config)
    run_mosaic(target_path, os.path.join(tmp_dir, "out_photo_embedding2.png"), renderer2, 8, 8)
    cache_files_after = set(os.listdir(cache_dir))
    assert cache_files_before == cache_files_after, "second run should reuse cache, not write a new file"
    print("test_photo_mode_embedding (cached): OK")


def test_embedding_settings_have_own_cache(tmp_dir, target_path, codebook_dir):
    """Features from different layers or input sizes must never be mixed up."""
    if _load_pretrained_model_or_skip("test_embedding_settings_have_own_cache") is None:
        return

    cache_dir = os.path.join(tmp_dir, "cache_settings")
    for layer, input_size in [("layer1", 64), ("layer2", 64), ("layer2", 32)]:
        build_renderer(MosaicConfig(mode="photo", target_path=target_path, output_path="unused.png",
                                    tile_width=8, tile_height=8, codebook_dir=codebook_dir, cache_dir=cache_dir,
                                    matcher="embedding", embedding_layer=layer, embedding_input_size=input_size))
    names = [name for name in os.listdir(cache_dir) if name.startswith("embeddings_")]
    assert len(names) == 3, names
    print("test_embedding_settings_have_own_cache: OK")


def test_photo_mode_hybrid(tmp_dir, codebook_dir):
    model = _load_pretrained_model_or_skip("test_photo_mode_hybrid")
    if model is None:
        return

    # A target with a genuinely flat half and a genuinely noisy half, so we
    # can confirm the hybrid matcher actually routes cells differently
    # rather than just "runs without crashing".
    target_path = os.path.join(tmp_dir, "hybrid_target.png")
    target = Image.new("RGB", (64, 32))
    px = target.load()
    rng = random.Random(0)
    for x in range(64):
        for y in range(32):
            if x < 32:
                px[x, y] = (80, 120, 200)  # flat region
            else:
                px[x, y] = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))  # noisy region
    target.save(target_path)

    output_path = os.path.join(tmp_dir, "out_hybrid.png")
    cache_dir = os.path.join(tmp_dir, "cache")
    config = MosaicConfig(mode="photo", target_path=target_path, output_path=output_path,
                           tile_width=8, tile_height=8, codebook_dir=codebook_dir,
                           matcher="hybrid", variance_threshold=300.0,
                           avoid_repeat_within=2, cache_dir=cache_dir)
    renderer = build_renderer(config)
    run_mosaic(target_path, output_path, renderer, 8, 8)

    assert os.path.exists(output_path)

    stats = renderer.matcher.stats()
    print("  hybrid stats:", stats)
    assert stats["color_matched"] > 0, "expected the flat half to be routed to color matching"
    assert stats["embedding_matched"] > 0, "expected the noisy half to be routed to embedding matching"
    print("test_photo_mode_hybrid: OK")


def test_different_batch_sizes_agree(tmp_dir, target_path, codebook_dir):
    """
    PhotoTileRenderer always exposes render_batch(), so the pipeline uses
    the batched path for photo mode regardless of --batch-size -- there's no
    separate "unbatched" code path left to compare against directly. What
    actually needs guarding is that --batch-size is purely a performance
    knob: different chunk sizes must produce pixel-identical output, since
    query_batch() is documented to match sequential query() one-for-one.
    """
    model = _load_pretrained_model_or_skip("test_different_batch_sizes_agree")
    if model is None:
        return

    cache_dir = os.path.join(tmp_dir, "cache")
    config = MosaicConfig(mode="photo", target_path=target_path, output_path="unused.png",
                           tile_width=8, tile_height=8, codebook_dir=codebook_dir,
                           matcher="embedding", avoid_repeat_within=3, cache_dir=cache_dir)

    renderer_a = build_renderer(config)
    out_default = run_mosaic(target_path, os.path.join(tmp_dir, "batch_check_default.png"),
                              renderer_a, 8, 8, batch_size=128)

    renderer_b = build_renderer(config)
    out_small = run_mosaic(target_path, os.path.join(tmp_dir, "batch_check_small.png"),
                            renderer_b, 8, 8, batch_size=7)  # deliberately odd/small

    assert np.array_equal(np.asarray(out_default), np.asarray(out_small)), \
        "different --batch-size values produced different pixels"
    print("test_different_batch_sizes_agree: OK")


def test_invalid_mode_raises(tmp_dir, target_path):
    try:
        build_renderer(MosaicConfig(mode="bogus", target_path=target_path, output_path="x.png"))
    except ValueError:
        print("test_invalid_mode_raises: OK")
        return
    raise AssertionError("expected ValueError for unknown mode")


if __name__ == "__main__":
    tmp_dir = tempfile.mkdtemp()
    try:
        codebook_dir, target_path = make_fixtures(tmp_dir)
        test_color_mode(tmp_dir, target_path)
        test_photo_mode(tmp_dir, target_path, codebook_dir)
        test_pretrained_embedding_shape(tmp_dir)
        test_photo_mode_embedding(tmp_dir, target_path, codebook_dir)
        test_embedding_settings_have_own_cache(tmp_dir, target_path, codebook_dir)
        test_photo_mode_hybrid(tmp_dir, codebook_dir)
        test_different_batch_sizes_agree(tmp_dir, target_path, codebook_dir)
        test_invalid_mode_raises(tmp_dir, target_path)
        print("\nAll smoke tests passed.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
