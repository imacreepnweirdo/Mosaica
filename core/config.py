"""
One place to describe a mosaic job, and one function that turns that
description into a ready-to-use Renderer. This is what keeps cli.py (and any
future GUI/notebook usage) from needing to know how each mode is wired up.
"""

import os
from dataclasses import dataclass
from typing import Optional, Union

from PIL import Image

from mosaica.matching.hybrid_matcher import DEFAULT_VARIANCE_FLOOR, DEFAULT_VARIANCE_PERCENTILE


@dataclass
class MosaicConfig:
    mode: str  # "color" or "photo"
    target_path: str
    output_path: str
    tile_width: int = 16  # size of one cell in the target
    tile_height: int = 16
    enlargement: int = 1
    # "auto" = from the faces in the target, a number, or None = one tile per tile_width pixels of the target
    tiles_across: Union[int, str, None] = "auto"
    larger_tiles: bool = False  # lets "auto" go down to 60 tiles across instead of 100
    split_faces: Optional[bool] = None  # smaller tiles on small faces; None = only if tiles_across is "auto"
    # These two are filled in by plan_grid() in faces/grid_plan.py:
    small_tile_areas: tuple = ()  # where the smaller tiles are
    target_faces: Optional[tuple] = None  # all faces in the target; None = nobody looked for them
    overlay: float = 0.2  # 0 to 0.3: how much of the target to blend over the finished mosaic
    output_tile_width: Optional[int] = None  # how big each cell is drawn; None = same as the cell

    # For prints, filled in by printing/export.py; see run_mosaic() in core/pipeline.py
    output_size: Optional[tuple] = None
    cut_off: tuple = (0, 0)

    # photo mode only
    codebook_dir: Optional[str] = None
    crops: int = 7  # the most tiles to cut from one photo; 1 = use each photo whole
    photo_list: Optional[str] = None  # JSON file with the photos in order; starred ones are drawn large
    large_photo_percent: float = 5.0  # width of a starred photo, as a part of the picture's width
    soft_order: float = 0.0  # 0 to 1: how strongly early photos go to the left and late ones to the right
    every_photo: bool = True  # use each photo at least once, even if it never fits best
    use_faces: bool = True  # find the faces: no tile cuts through one, and "auto" can choose the grid
    matcher: str = "color"  # "color", "embedding", or "hybrid" — which matching approach to use
    # hybrid matcher only, see matching/hybrid_matcher.py
    variance_threshold: Optional[float] = None  # None = set automatically from the two below
    variance_percentile: float = DEFAULT_VARIANCE_PERCENTILE
    variance_floor: float = DEFAULT_VARIANCE_FLOOR
    # These defaults were picked by measuring; see docs/family_results.md and
    # the results table in the README, which also has the flags for older looks.
    color_space: str = "lab"  # "lab" or "rgb": how average colors are compared
    avoid_radius: int = 2  # ban tiles placed within this many cells, in any direction; 0 = off
    embedding_layer: str = "layer1"  # which ResNet-18 stage to use: layer1 to layer4
    embedding_input_size: int = 64  # tiles are resized to this before the CNN sees them
    avoid_repeat_within: int = 6  # used when avoid_radius is 0: ban the last N tiles placed
    variety: float = 0.1  # 0.1 = choose randomly among tiles up to 10% worse than the best
    seed: int = 0  # for variety and random order: same seed, same picture
    fill_order: str = "random"  # shuffled, using the seed. "rows": left to right, top to bottom
    color_shift: float = 0.45  # 0 = untouched tiles, 1 = each tile takes on its cell's average color
    cache_dir: str = "cache"
    use_cache: bool = True

    @property
    def output_tile_size(self):
        """(width, height) of a drawn tile. The height follows the cell's shape."""
        if self.output_tile_width is None:
            return self.tile_width, self.tile_height
        return self.output_tile_width, max(1, round(self.output_tile_width * self.tile_height / self.tile_width))


def _large_picture(config, name, use_faces, size):
    """A starred photo at the size of size x size tiles, made from its original file."""
    from mosaica.codebook.crops import cut_centered
    from mosaica.core.photo import open_photo
    from mosaica.faces.detector import faces_in_file

    path = os.path.join(config.codebook_dir, name)
    photo = open_photo(path)
    faces = faces_in_file(path, config.cache_dir if config.use_cache else None, photo) if use_faces else []
    width, height = config.output_tile_size
    crop = cut_centered(photo, width / height, faces)
    picture = crop.resize((size * width, size * height), Image.LANCZOS)
    picture.info["original_width"] = crop.width  # to see later if that is enough for a print
    return picture


def build_renderer(config: MosaicConfig, embedding_extractor=None):
    """
    embedding_extractor: optional stand-in for the CNN, used by the analysis
    scripts (features saved on disk) and by tests (a tiny fake).
    """
    if config.mode == "color":
        from mosaica.rendering.color_block import ColorBlockRenderer
        return ColorBlockRenderer(*config.output_tile_size)

    if config.mode == "photo":
        if not config.codebook_dir:
            raise ValueError("photo mode requires codebook_dir")

        from mosaica.codebook.crops import crops_key
        from mosaica.codebook.loader import load_codebook
        from mosaica.codebook.order import order_photos
        from mosaica.codebook.scanner import folder_signature
        from mosaica.core.photo import photo_size
        from mosaica.faces.detector import can_find_faces
        from mosaica.matching.strategies import build_avoidance
        from mosaica.rendering.large_photos import SMALLEST, size_in_cells
        from mosaica.rendering.photo_tile import PhotoTileRenderer

        # Matching compares cells with tiles of the same size. Drawing can use
        # bigger tiles, which are made from the original photos, so they show
        # real detail. Each size has its own entry in the cache.
        cell_size = (config.tile_width, config.tile_height)
        how_to_cut = {"crops": config.crops, "shape": config.tile_width / config.tile_height,
                      "use_faces": config.use_faces and can_find_faces()}
        codebook = load_codebook(config.codebook_dir, *cell_size, config.cache_dir, config.use_cache, **how_to_cut)
        drawn_tiles = codebook.tiles
        if config.output_tile_size != cell_size:
            drawn_tiles = load_codebook(config.codebook_dir, *config.output_tile_size, config.cache_dir,
                                        config.use_cache, report=False, **how_to_cut).tiles  # reported above

        order = order_photos(codebook.photos, codebook.dates, config.photo_list, codebook.copies)
        for message in order.messages:
            print(f"[order] {message}")
        large_size = SMALLEST
        if order.starred:
            columns = config.tiles_across or photo_size(config.target_path)[0] * config.enlargement // config.tile_width
            large_size = size_in_cells(config.large_photo_percent, columns)
        starred = [(number, _large_picture(config, codebook.photos[number], how_to_cut["use_faces"], large_size))
                   for number in order.starred]

        # folder_signature() changes automatically if the codebook folder's
        # contents change, so a stale feature cache never gets reused by
        # mistake — same content-hash approach load_codebook() uses for tiles.
        # A stand-in extractor must never write to the real CNN's cache.
        use_feature_cache = config.use_cache and embedding_extractor is None
        signature = folder_signature(config.codebook_dir)
        embedding_cache_key = (f"embeddings_{signature}_{config.tile_width}x{config.tile_height}"
                               f"_resnet18_{config.embedding_layer}_{config.embedding_input_size}px"
                               f"_{crops_key(**how_to_cut)}")

        if config.matcher in ("embedding", "hybrid") and embedding_extractor is None:
            from mosaica.matching.embedding_matcher import EmbeddingFeatureExtractor
            embedding_extractor = EmbeddingFeatureExtractor(config.embedding_layer, config.embedding_input_size)

        avoidance, lookahead_k = build_avoidance(
            config.avoid_repeat_within, config.avoid_radius, config.variety, config.seed,
            codebook.photo_of, any_order=config.fill_order == "random" or bool(starred and config.avoid_radius),
            small_tiles=bool(config.small_tile_areas))

        soft_order = None
        if config.soft_order > 0:
            from mosaica.matching.soft_order import SoftOrder
            soft_order = SoftOrder(config.soft_order, order.photos, codebook.photo_of)

        if config.matcher == "color":
            from mosaica.matching.color_matcher import build_color_matcher
            matcher = build_color_matcher(avoidance, lookahead_k, config.color_space)
            cache_key = None  # mean color is cheap enough that caching isn't worth it

        elif config.matcher == "embedding":
            from mosaica.matching.embedding_matcher import build_embedding_matcher
            matcher = build_embedding_matcher(avoidance, lookahead_k, embedding_extractor)
            cache_key = embedding_cache_key

        elif config.matcher == "hybrid":
            from mosaica.matching.hybrid_matcher import build_hybrid_matcher
            matcher = build_hybrid_matcher(
                avoidance, lookahead_k, embedding_extractor, config.color_space,
                config.variance_threshold, config.variance_percentile, config.variance_floor)
            cache_key = embedding_cache_key  # only the embedding half of the hybrid needs this

        else:
            raise ValueError(f"Unknown matcher: {config.matcher!r} (expected 'color', 'embedding', or 'hybrid')")

        matcher.set_soft_order(soft_order)
        matcher.fit(
            codebook.tiles,
            cache_dir=config.cache_dir if (use_feature_cache and cache_key) else None,
            cache_key=cache_key,
        )

        return PhotoTileRenderer(matcher, drawn_tiles, config.color_shift, codebook.photo_of, codebook.photos,
                                 starred, order.photos if config.every_photo else None, soft_order, large_size)

    raise ValueError(f"Unknown mode: {config.mode!r} (expected 'color' or 'photo')")
