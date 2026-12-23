"""
One place to describe a mosaic job, and one function that turns that
description into a ready-to-use Renderer. This is what keeps cli.py (and any
future GUI/notebook usage) from needing to know how each mode is wired up.
"""

from dataclasses import dataclass
from typing import Optional

from mosaica.matching.hybrid_matcher import DEFAULT_VARIANCE_THRESHOLD


@dataclass
class MosaicConfig:
    mode: str  # "color" or "photo"
    target_path: str
    output_path: str
    tile_width: int = 16
    tile_height: int = 16
    enlargement: int = 1

    # photo mode only
    codebook_dir: Optional[str] = None
    matcher: str = "color"  # "color", "embedding", or "hybrid" — which matching approach to use
    variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD  # hybrid mode only — see matching/hybrid_matcher.py
    avoid_repeat_within: int = 6
    cache_dir: str = "cache"
    use_cache: bool = True


def build_renderer(config: MosaicConfig, embedding_extractor=None):
    """
    embedding_extractor: optional stand-in for the CNN, used by the analysis
    scripts (features saved on disk) and by tests (a tiny fake).
    """
    if config.mode == "color":
        from mosaica.rendering.color_block import ColorBlockRenderer
        return ColorBlockRenderer(config.tile_width, config.tile_height)

    if config.mode == "photo":
        if not config.codebook_dir:
            raise ValueError("photo mode requires codebook_dir")

        from mosaica.codebook.loader import load_codebook
        from mosaica.codebook.scanner import folder_signature
        from mosaica.rendering.photo_tile import PhotoTileRenderer

        tiles = load_codebook(
            config.codebook_dir,
            config.tile_width,
            config.tile_height,
            cache_dir=config.cache_dir,
            use_cache=config.use_cache,
        )

        # folder_signature() changes automatically if the codebook folder's
        # contents change, so a stale feature cache never gets reused by
        # mistake — same content-hash approach load_codebook() uses for tiles.
        # A stand-in extractor must never write to the real CNN's cache.
        use_feature_cache = config.use_cache and embedding_extractor is None
        signature = folder_signature(config.codebook_dir)
        embedding_cache_key = f"embeddings_{signature}_{config.tile_width}x{config.tile_height}_resnet18"

        if config.matcher == "color":
            from mosaica.matching.color_matcher import build_color_matcher
            matcher = build_color_matcher(avoid_repeat_within=config.avoid_repeat_within)
            cache_key = None  # mean color is cheap enough that caching isn't worth it

        elif config.matcher == "embedding":
            from mosaica.matching.embedding_matcher import build_embedding_matcher
            matcher = build_embedding_matcher(
                avoid_repeat_within=config.avoid_repeat_within,
                extractor=embedding_extractor,
            )
            cache_key = embedding_cache_key

        elif config.matcher == "hybrid":
            from mosaica.matching.hybrid_matcher import build_hybrid_matcher
            matcher = build_hybrid_matcher(
                avoid_repeat_within=config.avoid_repeat_within,
                variance_threshold=config.variance_threshold,
                embedding_extractor=embedding_extractor,
            )
            cache_key = embedding_cache_key  # only the embedding half of the hybrid needs this

        else:
            raise ValueError(f"Unknown matcher: {config.matcher!r} (expected 'color', 'embedding', or 'hybrid')")

        matcher.fit(
            tiles,
            cache_dir=config.cache_dir if (use_feature_cache and cache_key) else None,
            cache_key=cache_key,
        )

        return PhotoTileRenderer(matcher, tiles)

    raise ValueError(f"Unknown mode: {config.mode!r} (expected 'color' or 'photo')")
