"""
Check the options that change how a mosaic looks. Needs no CNN weights.

    python -m mosaica.tests.test_options
"""

import contextlib
import io
import os
import tempfile

import numpy as np
from PIL import Image

from mosaica import cli
from mosaica.analysis.metrics import repeat_scores
from mosaica.codebook import scanner
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import OutputTooLargeError, plan_output_size, run_config, run_mosaic
from mosaica.matching.color_matcher import build_color_matcher
from mosaica.matching.hybrid_matcher import build_hybrid_matcher
from mosaica.matching.strategies import NeighborhoodAvoidance, TilePicker, build_avoidance
from mosaica.rendering.photo_tile import PhotoTileRenderer, mean_color
from mosaica.tests.test_batching import FakeEmbeddingExtractor
from mosaica.tests.test_crops import save_photos


def test_automatic_threshold():
    """The threshold comes from the picture, but never goes below the floor."""
    tiles = flat_tiles()
    noise = np.random.default_rng(0)
    flat = [Image.new("RGB", (8, 8), (90, 120, 200))] * 100
    # 100 cells, each one busier than the last
    busier = [Image.fromarray(noise.integers(0, 50 + 2 * i, (8, 8, 3), dtype=np.uint8)) for i in range(100)]

    def embedding_cells(cells, **options):
        avoidance, lookahead_k = build_avoidance()
        matcher = build_hybrid_matcher(avoidance, lookahead_k, FakeEmbeddingExtractor(), **options)
        matcher.fit(tiles)
        matcher.prepare(iter(cells))
        matcher.query_batch(cells)
        return matcher.stats()["embedding_matched"]

    assert embedding_cells(busier, variance_percentile=85) == 15
    assert embedding_cells(busier, variance_percentile=70) == 30
    assert embedding_cells(flat, variance_percentile=85) == 0
    assert embedding_cells(flat, variance_percentile=85, variance_floor=0) == 100, "this is why the floor exists"
    assert embedding_cells(busier, variance_percentile=85, variance_threshold=0) == 100, "a given threshold wins"
    print("test_automatic_threshold: OK")


def make_config(folder, **options):
    """A tiny target and codebook with real detail in every photo."""
    rng = np.random.default_rng(0)
    codebook = os.path.join(folder, "photos")
    if not os.path.exists(codebook):
        os.makedirs(codebook)
        for i in range(15):
            pixels = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(os.path.join(codebook, f"{i}.png"))
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(os.path.join(folder, "target.png"))
    return MosaicConfig(mode="photo", target_path=os.path.join(folder, "target.png"),
                        output_path=os.path.join(folder, "out.png"), codebook_dir=codebook,
                        cache_dir=os.path.join(folder, "cache"), **options)


def test_output_tile_size(folder):
    small = make_config(folder, color_shift=0)  # untouched tiles, so pixels can be compared
    big = make_config(folder, color_shift=0, output_tile_width=64)
    renderers = []
    for config in (small, big):
        renderer = build_renderer(config)
        output = run_mosaic(config.target_path, config.output_path, renderer, 16, 16,
                            output_tile_size=config.output_tile_size)
        renderers.append(renderer)
    assert output.size == (4 * 64, 3 * 64)
    assert renderers[0].tile_at == renderers[1].tile_at, "drawing size must not change the matching"

    # Real detail: a 64 px tile must equal the original photo shrunk to 64 px,
    # not a 16 px tile blown up.
    first = renderers[1].tile_at[0, 0]
    original = Image.open(scanner.find_images(big.codebook_dir)[first]).convert("RGB")
    drawn = output.crop((0, 0, 64, 64))
    assert np.array_equal(np.asarray(drawn), np.asarray(original.resize((64, 64), Image.LANCZOS)))

    # Each size has its own cache entry.
    names = os.listdir(big.cache_dir)
    assert any("16x16" in name for name in names) and any("64x64" in name for name in names)
    print("test_output_tile_size: OK")


def test_tiles_across(folder):
    """The grid follows the option, not the photo's size, and nothing is cut off."""
    path = os.path.join(folder, "wide.png")
    for size in [(300, 200), (1111, 741)]:
        Image.linear_gradient("L").resize(size).convert("RGB").save(path)
        planned = plan_output_size(path, 16, 16, tiles_across=30)
        config = MosaicConfig(mode="color", target_path=path, output_path="unused", tiles_across=30)
        made = run_mosaic(path, os.path.join(folder, "out.png"), build_renderer(config), 16, 16,
                          tiles_across=config.tiles_across)
        assert planned == made.size == (30 * 16, 20 * 16)
        assert made.getpixel((0, made.height - 1))[0] > 240, "the bottom edge of the photo is missing"
    print("test_tiles_across: OK")


def test_overlay(folder):
    """0 changes nothing; 0.3 is exactly 70% mosaic and 30% photo, lined up with it."""
    config = make_config(folder, output_tile_width=40)
    photo = Image.open(config.target_path)
    results = {}
    for overlay in (0, 0.3):
        results[overlay] = np.asarray(run_mosaic(
            config.target_path, config.output_path, build_renderer(config), 16, 16,
            output_tile_size=config.output_tile_size, overlay=overlay), dtype=float)
    expected = 0.7 * results[0] + 0.3 * np.asarray(photo.resize((160, 120), Image.LANCZOS), dtype=float)
    assert np.abs(results[0.3] - expected).max() <= 1

    # A tall picture is blended in strips, and leftover edges are not stretched into view.
    path = os.path.join(folder, "tall.png")
    tall = Image.linear_gradient("L").resize((70, 1000)).convert("RGB")
    tall.save(path)
    plain = MosaicConfig(mode="color", target_path=path, output_path=config.output_path)
    made = run_mosaic(path, plain.output_path, build_renderer(plain), 16, 16, overlay=0.3)
    without = run_mosaic(path, plain.output_path, build_renderer(plain), 16, 16)
    expected = Image.blend(without, tall.crop((0, 0, 64, 992)), 0.3)
    assert np.abs(np.asarray(made, dtype=int) - np.asarray(expected, dtype=int)).max() <= 1

    try:
        run_mosaic(config.target_path, config.output_path, build_renderer(config), 16, 16, overlay=0.5)
    except ValueError as error:
        assert "overlay" in str(error)
    else:
        raise AssertionError("expected ValueError")
    print("test_overlay: OK")


def test_huge_output_is_refused(folder):
    config = make_config(folder)
    try:
        plan_output_size(config.target_path, 16, 16, output_tile_size=(5000, 5000))
    except OutputTooLargeError as error:
        assert "megapixels" in str(error)
        print("test_huge_output_is_refused: OK")
        return
    raise AssertionError("expected OutputTooLargeError")


def test_defaults_and_old_look(folder):
    """Without flags: the look chosen for family photos. With flags: the look from before."""
    photos = save_photos(os.path.join(folder, "color_blocks"), 30)
    files = {"target_path": os.path.join(folder, "flat_target.png"), "output_path": os.path.join(folder, "cli.png"),
             "codebook_dir": photos, "cache_dir": os.path.join(folder, "cache")}
    Image.linear_gradient("L").resize((320, 64)).convert("RGB").save(files["target_path"])

    def with_flags(flags, mode="photo"):
        cli.main(["--mode", mode, "--target", files["target_path"], "--output", files["output_path"],
                  "--codebook-dir", photos, "--cache-dir", files["cache_dir"], *flags.split()])
        return np.asarray(Image.open(files["output_path"]))

    def with_options(**options):
        config = MosaicConfig(mode="photo", **files, **options)
        return np.asarray(run_config(config, build_renderer(config)))

    new = with_options(crops=7, use_faces=True, tiles_across=100, fill_order="random", color_shift=0.45, overlay=0.2)
    assert new.shape == (20 * 16, 100 * 16, 3)
    assert MosaicConfig.tiles_across == "auto"  # 100 here, because this target has no faces
    assert np.array_equal(with_flags(""), new)

    old = with_options(crops=1, use_faces=False, tiles_across=None, fill_order="rows", color_shift=0.3, overlay=0,
                       every_photo=False)
    assert old.shape == (64, 320, 3)
    old_look = "--crops 1 --no-faces --tiles-across 0 --fill-order rows --color-shift 0.3 --overlay 0 --no-every-photo"
    assert np.array_equal(with_flags(old_look), old)

    # Color mode is still flat blocks of --tile-width pixels, without an overlay.
    blocks = with_flags("", mode="color")
    assert blocks.shape == (64, 320, 3) and (blocks[:16, :16] == blocks[0, 0]).all()

    for flags in ("--enlargement 2", "--avoid-radius 0", "--tiles-across -1", "--overlay 0.5"):
        try:
            with contextlib.redirect_stderr(io.StringIO()) as message:
                with_flags(flags)
        except SystemExit:
            assert "error: " in message.getvalue()
        else:
            raise AssertionError(f"{flags} should be refused")
    print("test_defaults_and_old_look: OK")


def flat_tiles(count=30):
    rng = np.random.default_rng(0)
    return [Image.new("RGB", (8, 8), tuple(rng.integers(0, 256, 3).tolist())) for _ in range(count)]


def choose_grid(options, width=15, height=10):
    """Tiles chosen for a completely flat grey picture, the hardest case for repeats."""
    avoidance, lookahead_k = build_avoidance(**options)
    matcher = build_color_matcher(avoidance, lookahead_k)
    matcher.fit(flat_tiles())
    positions = [(x, y) for y in range(height) for x in range(width)]
    cells = [Image.new("RGB", (8, 8), (128, 128, 128))] * len(positions)
    return np.array(matcher.query_batch(cells, positions)).reshape(height, width)


def test_radius_stops_all_near_repeats():
    assert repeat_scores(choose_grid({"avoid_repeat_within": 6}))["repeat_near"] > 0
    assert repeat_scores(choose_grid({"avoid_radius": 2}))["repeat_near"] == 0
    assert repeat_scores(choose_grid({"avoid_radius": 2, "variety": 0.5}))["repeat_near"] == 0
    print("test_radius_stops_all_near_repeats: OK")


def test_radius_with_tiny_codebook():
    """With only 3 tiles, repeats cannot be avoided, but it must still work."""
    avoidance = NeighborhoodAvoidance(radius=2)
    chosen = [avoidance.choose([0, 1, 2], position=(x, 0)) for x in range(6)]
    assert chosen == [0, 1, 2, 0, 1, 2]
    print("test_radius_with_tiny_codebook: OK")


def test_variety():
    options = {"avoid_radius": 2, "variety": 0.5}
    first = choose_grid({**options, "seed": 1})
    assert np.array_equal(first, choose_grid({**options, "seed": 1})), "same seed must give the same picture"
    assert not np.array_equal(first, choose_grid({**options, "seed": 2}))

    # Tiles further than the limit must never be chosen.
    picker = TilePicker(variety=0.5)
    picks = {picker.pick([7, 8, 9], [10.0, 14.9, 15.1], (x, 0)) for x in range(50)}
    assert picks == {7, 8}
    print("test_variety: OK")


def test_color_shift():
    tile = Image.new("RGB", (8, 8), (100, 100, 100))
    cell = Image.new("RGB", (8, 8), (200, 100, 50))
    for shift, expected in [(0, (100, 100, 100)), (0.5, (150, 100, 75)), (1, (200, 100, 50))]:
        avoidance, lookahead_k = build_avoidance()
        matcher = build_color_matcher(avoidance, lookahead_k)
        matcher.fit([tile])
        drawn = PhotoTileRenderer(matcher, [tile], color_shift=shift).render(cell)
        assert np.allclose(mean_color(drawn), expected)
    print("test_color_shift: OK")


if __name__ == "__main__":
    test_radius_stops_all_near_repeats()
    test_radius_with_tiny_codebook()
    test_variety()
    test_color_shift()
    test_automatic_threshold()
    with tempfile.TemporaryDirectory() as folder:
        test_output_tile_size(folder)
        test_huge_output_is_refused(folder)
        test_tiles_across(folder)
        test_overlay(folder)
        test_defaults_and_old_look(folder)
    print("\nAll option tests passed.")
