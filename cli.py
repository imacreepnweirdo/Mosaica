"""
Usage:
    python -m mosaica.cli --mode color --target in.jpg --output out.png --tile-width 10 --tile-height 10
    python -m mosaica.cli --mode photo --target in.jpg --output out.png --codebook-dir photos/ --tile-width 16 --tile-height 16 --matcher color
    python -m mosaica.cli --mode photo --target in.jpg --output out.png --codebook-dir photos/ --tile-width 16 --tile-height 16 --matcher embedding --batch-size 128
    python -m mosaica.cli --mode photo --target in.jpg --output out.png --codebook-dir photos/ --tile-width 16 --tile-height 16 --matcher hybrid --batch-size 128
"""

import argparse

from mosaica.codebook.crops import MAX_CROPS
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.overlay import MAX_OVERLAY
from mosaica.core.photo import PhotoError
from mosaica.core.pipeline import DEFAULT_BATCH_SIZE, DEFAULT_MAX_OUTPUT_PIXELS, plan_output_size, run_config
from mosaica.faces.grid_plan import plan_grid
from mosaica.printing.export import PrintOptions, finish_print, prepare_print
from mosaica.printing.layout import PAPERS
from mosaica.rendering.large_photos import numbered_preview


def print_photo_use(counts):
    """counts: (file name, times used) for every photo, most used first."""
    tiles = sum(count for _, count in counts)
    unused = [name for name, count in counts if count == 0]
    print(f"[photos] {len(counts) - len(unused)} of {len(counts)} photos used. Most used:")
    for name, count in counts[:3]:
        print(f"  {name}: {count} times ({100 * count / tiles:.0f}% of the tiles)")
    if unused:
        print(f"  never used: {', '.join(unused)}")


def number_or_auto(text):
    return text if text == "auto" else int(text)


def main(arguments=None):
    """arguments: a list of flags, used by the tests. Default: what was typed on the command line."""
    parser = argparse.ArgumentParser(description="Generate a mosaic from a target image.")

    parser.add_argument("--mode", choices=["color", "photo"], required=True)
    parser.add_argument("--target", required=True, help="Path to the target image")
    parser.add_argument("--output", required=True, help="Where to save the mosaic")
    parser.add_argument("--tile-width", type=int, default=16, help="width of one cell in pixels; with --tiles-across 0 this decides how many tiles there are")
    parser.add_argument("--tile-height", type=int, default=16, help="height of one cell in pixels")
    parser.add_argument("--output-tile-width", type=int, default=None,
                         help="draw each cell this wide, using detail from the original photos, e.g. 64. "
                              "The height follows the cell's shape. Default: same as the cell.")
    parser.add_argument("--max-output-megapixels", type=float, default=DEFAULT_MAX_OUTPUT_PIXELS / 1e6,
                         help="stop if the finished picture would be larger than this")
    parser.add_argument("--enlargement", type=int, default=1,
                         help="with --tiles-across 0: enlarge the target first, for more tiles")

    # No default here, because it depends on the mode: see below.
    parser.add_argument("--tiles-across", type=number_or_auto,
                         help="make the mosaic this many tiles wide, whatever the size of the target. auto: "
                              "choose from the faces in the target, so that they can be recognised. 0: one tile "
                              f"for every --tile-width pixels instead. Default: {MosaicConfig.tiles_across} in photo "
                              "mode, 0 in color mode.")
    parser.add_argument("--larger-tiles", action="store_true",
                         help="with --tiles-across auto: allow down to 60 tiles across instead of 100. The photos in "
                              "the tiles are easier to see, but big faces are coarser.")
    parser.add_argument("--overlay", type=float,
                         help=f"0 to {MAX_OVERLAY}: blend this much of the target over the finished mosaic. Makes "
                              f"faces clearer, but tints every tile. Default: {MosaicConfig.overlay} in photo mode, "
                              "0 in color mode.")

    parser.add_argument("--split-faces", action=argparse.BooleanOptionalAction,
                         help="put 2 x 2 smaller tiles in place of each one on faces that would be less than 15 "
                              "tiles wide. Default: only with --tiles-across auto.")

    # prints, photo mode only
    parser.add_argument("--print-size", help=f"make files that are ready to print, a PNG and a PDF named like --output: "
                        f"{', '.join(PAPERS)} (inches), or your own size such as 300x400mm or 10x14in")
    parser.add_argument("--orientation", choices=["auto", "portrait", "landscape"], default=PrintOptions.orientation,
                        help="with --print-size. auto: like the target photo")
    parser.add_argument("--fit", choices=["crop", "border"], default=PrintOptions.fit,
                        help="with --print-size. crop: fill the page, without cutting a face. border: the whole photo, "
                             "with white around it")
    parser.add_argument("--dpi", type=int, default=PrintOptions.dpi, help="with --print-size: pixels per printed inch")
    parser.add_argument("--bleed", type=float, default=PrintOptions.bleed, metavar="MM",
                        help="with --print-size: add this many mm at each edge, which the print shop cuts off. Often 3.")
    parser.add_argument("--border", type=float, default=PrintOptions.border, metavar="MM",
                        help="with a white border: its smallest width in mm")

    # photo mode only
    parser.add_argument("--codebook-dir", default=None, help="Folder of images to use as tiles (photo mode)")
    parser.add_argument("--photo-list", help="photo mode: JSON file with the photos in order, such as "
                         '[{"file": "wedding.jpg", "starred": true}, {"file": "beach.jpg"}]. Starred photos are '
                         "drawn large, in that order.")
    parser.add_argument("--large-photos", type=float, default=MosaicConfig.large_photo_percent, metavar="PERCENT",
                        help="with --photo-list: how wide each starred photo is, in percent of the picture's width. "
                             "Rounded to whole cells, at least 3.")
    parser.add_argument("--numbered-preview", help="with --photo-list: also save a small copy of the mosaic here, "
                         "with numbers on the large photos")
    parser.add_argument("--soft-order", type=float, default=MosaicConfig.soft_order,
                        help="photo mode: 0 to 1, how strongly early photos go to the left and late ones to the right. "
                             "Costs quality.")
    parser.add_argument("--every-photo", action=argparse.BooleanOptionalAction, default=MosaicConfig.every_photo,
                        help="photo mode: use every photo at least once, even if its colors never fit best")
    parser.add_argument("--crops", type=int, default=MosaicConfig.crops, choices=range(1, MAX_CROPS + 1),
                         help="photo mode: the most tiles to cut from one photo. 1 uses each photo whole; 7 adds "
                              "up to 6 closer crops. All crops count as the same photo for repeats.")
    parser.add_argument("--no-faces", action="store_true",
                         help="do not look for faces in the photos; tiles can then cut through them, and "
                              "--tiles-across auto cannot use them")
    parser.add_argument("--matcher", choices=["color", "embedding", "hybrid"], default="color",
                         help="color: fast, mean-RGB. embedding: slower, CNN-based, texture-aware. "
                              "hybrid: routes each cell to color or embedding based on how textured it is.")
    parser.add_argument("--variance-percentile", type=float, default=MosaicConfig.variance_percentile,
                         help="hybrid matcher only: sets the flat/textured cutoff from the picture itself. 95 sends "
                              "the busiest 5%% of its cells to the embedding matcher.")
    parser.add_argument("--variance-floor", type=float, default=MosaicConfig.variance_floor,
                         help="hybrid matcher only: the automatic cutoff never goes below this, so flat pictures "
                              "stay with the color matcher")
    parser.add_argument("--variance-threshold", type=float, default=None,
                         help="hybrid matcher only: use this exact pixel variance as the cutoff instead of "
                              "--variance-percentile. The routing stats printed after each run help to pick one.")
    parser.add_argument("--embedding-layer", choices=["layer1", "layer2", "layer3", "layer4"],
                         default=MosaicConfig.embedding_layer,
                         help="embedding/hybrid matchers only: which ResNet-18 stage to take features from")
    parser.add_argument("--embedding-input-size", type=int, default=MosaicConfig.embedding_input_size,
                         help="embedding/hybrid matchers only: cells are resized to this many pixels for the CNN; "
                              "64 is much faster than 224")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                         help="embedding/hybrid matchers only: how many cells' CNN embeddings to compute per "
                              "forward pass. Bigger = faster (up to your CPU/GPU memory limit), smaller = less "
                              "memory used at once.")
    parser.add_argument("--color-space", choices=["rgb", "lab"], default=MosaicConfig.color_space,
                         help="how average colors are compared; lab is closer to human vision")
    parser.add_argument("--avoid-radius", type=int, default=MosaicConfig.avoid_radius,
                         help="ban tiles already placed within this many cells in any direction, including the "
                              "rows above. 0 switches to --avoid-repeat-within instead, and needs --fill-order rows.")
    parser.add_argument("--avoid-repeat-within", type=int, default=MosaicConfig.avoid_repeat_within,
                         help="only used with --avoid-radius 0: ban the last N tiles placed")
    parser.add_argument("--variety", type=float, default=MosaicConfig.variety,
                         help="choose randomly among tiles up to this much worse than the best one "
                              "(0.25 = 25%%); 0 always takes the best")
    parser.add_argument("--seed", type=int, default=MosaicConfig.seed, help="seed for --variety and --fill-order random")
    parser.add_argument("--fill-order", choices=["rows", "random"], default=MosaicConfig.fill_order,
                         help="order in which tiles are chosen. random breaks up rows of repeated tiles in plain areas.")
    parser.add_argument("--color-shift", type=float, default=MosaicConfig.color_shift,
                         help="0 to 1: recolor each tile this far towards its cell's average color")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--no-cache", action="store_true")

    args = parser.parse_args(arguments)
    # These two were chosen for photo mosaics. Color mode stays what it was: flat
    # blocks of --tile-width pixels.
    is_photo = args.mode == "photo"
    if args.tiles_across is None:
        args.tiles_across = MosaicConfig.tiles_across if is_photo else 0
    if args.overlay is None:
        args.overlay = MosaicConfig.overlay if is_photo else 0

    if args.tiles_across != "auto" and args.tiles_across < 0:
        parser.error("--tiles-across must be auto, at least 1, or 0 for one tile per --tile-width pixels")
    if args.tiles_across and args.enlargement != 1:
        parser.error("--enlargement only works with --tiles-across 0")
    if args.larger_tiles and args.tiles_across != "auto":
        parser.error("--larger-tiles only works with --tiles-across auto")
    if args.split_faces and (args.no_faces or not args.tiles_across):
        parser.error("--split-faces does not work with --no-faces or --tiles-across 0")
    if args.photo_list and not is_photo or args.numbered_preview and not args.photo_list:
        parser.error("--photo-list needs --mode photo, and --numbered-preview needs --photo-list")
    if args.print_size and not (is_photo and args.tiles_across and args.output_tile_width is None):
        parser.error("--print-size needs --mode photo, and chooses the size of the tiles itself: leave out "
                     "--output-tile-width and --tiles-across 0")
    if not 0 < args.large_photos <= 30:
        parser.error("--large-photos must be more than 0 and at most 30 percent")
    if not 0 <= args.soft_order <= 1:
        parser.error("--soft-order must be from 0 to 1")
    if not 0 <= args.overlay <= MAX_OVERLAY:
        parser.error(f"--overlay must be between 0 and {MAX_OVERLAY}")

    config = MosaicConfig(
        mode=args.mode,
        target_path=args.target,
        output_path=args.output,
        tile_width=args.tile_width,
        tile_height=args.tile_height,
        enlargement=args.enlargement,
        tiles_across=args.tiles_across or None,
        larger_tiles=args.larger_tiles,
        split_faces=args.split_faces,
        overlay=args.overlay,
        output_tile_width=args.output_tile_width,
        codebook_dir=args.codebook_dir,
        crops=args.crops,
        use_faces=not args.no_faces,
        photo_list=args.photo_list,
        large_photo_percent=args.large_photos,
        every_photo=args.every_photo,
        soft_order=args.soft_order,
        matcher=args.matcher,
        variance_threshold=args.variance_threshold,
        variance_percentile=args.variance_percentile,
        variance_floor=args.variance_floor,
        embedding_layer=args.embedding_layer,
        embedding_input_size=args.embedding_input_size,
        color_space=args.color_space,
        avoid_radius=args.avoid_radius,
        avoid_repeat_within=args.avoid_repeat_within,
        variety=args.variety,
        seed=args.seed,
        fill_order=args.fill_order,
        color_shift=args.color_shift,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
    )

    max_output_pixels = args.max_output_megapixels * 1e6
    photo = None
    try:
        if args.print_size:
            config, photo, layout = prepare_print(config, PrintOptions(
                args.print_size, args.orientation, args.fit, args.bleed, args.border, args.dpi))
        else:
            config, messages = plan_grid(config)
            for message in messages:
                print(f"[grid] {message}")
            # Check the size first: preparing the codebook can be slow.
            plan_output_size(config.target_path, config.tile_width, config.tile_height, config.enlargement,
                             config.output_tile_size, max_output_pixels, config.tiles_across)
        renderer = build_renderer(config)
        mosaic = run_config(config, renderer, batch_size=args.batch_size, max_output_pixels=max_output_pixels,
                            photo=photo, save=not args.print_size)
        if args.print_size:
            finish_print(mosaic, config, renderer, photo, layout)
    except PhotoError as error:  # tile photos with problems are skipped, so this is always the target
        parser.error(f"the target photo {config.target_path} cannot be used: {error}")
    except ValueError as error:
        parser.error(str(error))

    if args.numbered_preview:
        numbered_preview(mosaic, renderer.large_photos, *renderer.grid_size).save(args.numbered_preview)
        print(f"[large] numbered preview -> {args.numbered_preview}")
    if hasattr(renderer, "photo_counts"):
        print_photo_use(renderer.photo_counts())

    # If this run used the hybrid matcher, print routing stats so the
    # threshold can be tuned on the next run — e.g. if almost everything
    # got routed to one side, --variance-threshold probably needs adjusting.
    matcher = getattr(renderer, "matcher", None)
    if matcher is not None and hasattr(matcher, "stats"):
        stats = matcher.stats()
        if stats:
            print("\n[hybrid matcher routing stats]")
            for key, value in stats.items():
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
