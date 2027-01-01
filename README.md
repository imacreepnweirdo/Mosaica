# mosaica

Turns a family photo into a mosaic made of your other photos, ready to print.

![A family on a bench, as a mosaic of 50 other photos](docs/images/family_mosaic.jpg)

*120 tiles across, all made from the same 50 photos. Five starred photos are drawn larger.*

| Close up | The web page |
|---|---|
| ![The girl's face and a starred photo, close up](docs/images/close_up.jpg) | ![The web page with photos, stars and a preview](docs/images/web_page.jpg) |

## What it does

- **Faces stay recognisable.** It finds the faces, chooses a grid that is fine enough for them, and uses smaller tiles on small faces.
- **Every photo is used**, at least once. Star the most important ones and they are drawn larger, away from everybody's head.
- **Ready to print.** It saves a PDF and a PNG at the exact size (A4, A3, 12x18 or 16x24 inches, or your own), and cuts through no face when it crops.
- **Made for phone photos.** It reads HEIC, turns photos upright, and leaves out damaged files and copies, such as the ones WhatsApp makes.
- **Private.** Everything happens on your own computer. The web page deletes your photos when you say so, or after a time you choose.

![Three portraits as mosaics](docs/images/portraits.jpg)

## Quick start

You need Python 3 (tested with 3.13 on Windows). The folder must be called `mosaica`, in small letters, and the commands run from the folder above it.

```bash
git clone https://github.com/imacreepnweirdo/Mosaica.git mosaica
pip install pillow pillow-heif numpy scipy flask "opencv-python-headless>=5"
python -m mosaica.faces.fetch_model     # the face detection model, 230 KB, once
python -m mosaica.web.app
```

Then open <http://127.0.0.1:5000>, choose a main photo, add your other photos and make a preview. More about it: [Web page](#web-page).

Or from the command line:

```bash
python -m mosaica.cli --mode photo --target family.jpg --codebook-dir photos/ --output print.png --print-size A3
```

All options: [Usage](#usage). PyTorch is only needed for the optional [embedding matchers](#architecture).

## Why this project exists

It was built as a learning project while picking up PyTorch and CNNs, and is now becoming a family photo gift. It started as a simple "average the color of a region, draw a square" script, and grew in two directions at once: a real photomosaic (matching regions to real photos, not just flat color), and a vehicle for learning PyTorch/CNNs hands-on by using a pretrained CNN to make that matching smarter than plain color-averaging — and, later, learning what happens when a smarter matcher isn't calibrated correctly.

It is inspired by [worldveil/photomosaic](https://github.com/worldveil/photomosaic), but built independently: see [Design notes](#design-notes-vs-the-reference-project).

## Architecture

Two modes share one pipeline. **`photo` mode** replaces each grid cell with the best fitting photo from a folder. **`color` mode** draws a flat square of the cell's average color, and needs no photos.

```
target image
     │
     ▼
  core/grid.py          splits the image into a grid of cells
     │
     ▼
  matching/*.py         (photo mode only) picks a tile for each cell:
     │                    1. rank   which tiles look most like this cell?
     │                    2. choose which of those was not used nearby?
     ▼
  rendering/*.py        draws the cell: a flat color, or the chosen photo
     │                    (optionally recolored, optionally bigger than the cell)
     ▼
  core/pipeline.py      runs the steps above in batches and assembles the output
```

- **`FeatureExtractor`** (`matching/base.py`) turns an image into a vector for similarity search:
  - `ColorFeatureExtractor`: the average color, compared in Lab (default) or RGB. Lab distances are closer to the differences people see.
  - `EmbeddingFeatureExtractor`: numbers taken from a chosen stage of a pretrained ResNet-18, averaged over the image and scaled to length 1. For vectors of length 1, `||u-v||² = 2 - 2·cos_sim(u,v)`, so an ordinary nearest-distance search is also a cosine-similarity search. Slow, so codebook features are cached, with the layer, input size and tile size in the cache key.
- **`NearestNeighborMatcher`** (`matching/base.py`) combines any `FeatureExtractor` with any `AvoidanceStrategy`.
- **`HybridMatcher`** (`matching/hybrid_matcher.py`) sends flat cells to color matching and busy cells to embedding matching. "Busy" is decided from the picture's own variances (`--variance-percentile`), or by a fixed `--variance-threshold`.
- **`AvoidanceStrategy`** (`matching/strategies.py`) decides which ranked candidate to use:
  - `NeighborhoodAvoidance` (default): no tile already placed within *N* cells in any direction, including the rows above.
  - `CooldownAvoidance`: no tile used in the last *N* picks. It only looks back along the row, so a tile could land right under itself.
  - Both can use a `TilePicker` with some variety: a seeded random choice among tiles that match almost as well as the best.
- **`Renderer`** (`rendering/base.py`): `ColorBlockRenderer` and `PhotoTileRenderer`. The pipeline does not know which one, or which matcher, is running.

### Batched inference

`NearestNeighborMatcher.query_batch()`, `HybridMatcher.query_batch()`, and `PhotoTileRenderer.render_batch()` let the pipeline process many cells' feature extraction in one call instead of one cell at a time. `core/pipeline.py` uses this automatically whenever a renderer supports it (`ColorBlockRenderer` doesn't need it and is unaffected). This matters a lot for a CNN: batching is dramatically more efficient than one forward pass per image.

**Guarantee:** batching changes speed, never output. This works because matching is split into two steps:

1. **Rank** candidate tiles for each cell (`rank_batch()`). A cell's ranking depends on that cell alone, so many cells can be ranked together.
2. **Choose** one tile per cell. The cooldown remembers recent picks, so this step always runs one cell at a time, in grid order.

`tests/test_batching.py` checks that `query_batch()` picks the same tiles as `query()` for the color, embedding and hybrid matchers, at batch sizes 1, 7, 32 and 128, on a mix of flat and textured cells.

> This guarantee used to be wrong for the hybrid matcher. It chose tiles for all color cells in a batch first and then for all embedding cells, although both share one cooldown list. Results changed with `--batch-size`, and tiles could repeat closer together than the cooldown allows. Measured on 8 photos (7,800 cells) at the default batch size of 128, the bug changed 781 cells (10.0%) at threshold 3000 and 2,245 cells (28.8%) at threshold 300.

### Project layout

```
mosaica/
  core/       grid.py, pipeline.py, color.py (RGB → Lab), config.py (options → Renderer factory),
              photo.py (the one place photos are opened), overlay.py
  codebook/   scanner.py, cache.py, loader.py, crops.py (several tiles from one photo),
              copies.py (photos that were saved again), order.py (order and stars of the photos)
  matching/   base.py (interfaces + NearestNeighborMatcher), color_matcher.py, embedding_matcher.py,
              hybrid_matcher.py, strategies.py, soft_order.py (early photos to the left)
  rendering/  base.py, color_block.py, photo_tile.py, large_photos.py (starred photos)
  faces/      detector.py (finds faces), grid_plan.py (chooses the grid and the small tiles),
              fetch_model.py (downloads the model once)
  models/     pretrained_embedding.py (ResNet-18 feature extractor)
  analysis/   targets.py, feature_store.py, metrics.py, evaluate.py, run_baseline.py, embedding_speed.py,
              family_targets.py (test targets and customer set for the gift product), face_boxes.json,
              family_eval.py (scores for those targets), family_pictures.py (comparison pictures),
              face_check.py (detected faces against hand-marked ones)
  printing/   layout.py (paper, crop), files.py (PNG and PDF), export.py (ties them to the pipeline),
              real_test.py (an A3 print and a test sheet from one private folder)
  web/        app.py (answers the browser), jobs.py (private folders, limits, deletion), photos.py (uploads),
              maker.py and make.py (run the pipeline for a job), templates/, static/ (the page)
  examples/   inspect_embedding.py, fetch_codebook_images.py
  cli.py      argparse entry point
  tests/      test_smoke.py, test_batching.py, test_options.py, test_crops.py, test_metrics.py,
              test_web.py, test_jobs.py, test_photos.py, test_faces.py, test_grid_plan.py, test_small_tiles.py,
              test_order.py, test_copies.py, test_large_photos.py, test_every_photo.py,
              test_soft_order.py, test_printing.py, test_fetch.py, test_family_targets.py
```

## Status

- **Phase 1 — Core architecture ✅** Grid splitting, codebook loading with content-hash caching, color and photo modes, cooldown-based repeat avoidance.
- **Phase 2 — PyTorch introduction ✅** `models/pretrained_embedding.py`, a pretrained ResNet-18 with its classifier head replaced by `nn.Identity()`. Learned: embedding values are post-ReLU (≥0), cosine similarity (not raw stats) is the right comparison, verified via a self-similarity sanity check (~1.0) and a real bird-vs-tree comparison (~0.53 — different subjects, shared visual structure).
- **Phase 3 — Embedding-based matching ✅** `EmbeddingFeatureExtractor`, plugged into the existing `NearestNeighborMatcher` with zero changes to the pipeline or CLI, exactly as planned.
- **Phase 3.5 — Hybrid matching, a real calibration bug, and a ~30x speedup ✅** See below — this is the part worth reading in detail.
- **Phase 4 — Measuring quality ✅** `analysis/` scores mosaics of 8 fixed photos on color, structure, detail, repeats and tile recoloring. See [Results](#results). (Embedding-space visualization with t-SNE/PCA is still an idea, not built.)
- **Phase 5 — Better pictures ✅** 2-D repeat avoidance, Lab matching, variety, color shift, separate output tile size, automatic hybrid threshold.
- **Phase 6 — Family photos ✅** Phone photos, several crops per photo, face detection, a grid that fits the faces, order, starred photos, every photo used. Measured in [docs/family_results.md](docs/family_results.md).
- **Phase 7 — Prints and web page ✅** PDF and PNG at the exact size, and a private local web page for the whole job.
- **Fine-tuning an embedding model — not pursued.** See [Why there is no fine-tuning](#why-there-is-no-fine-tuning).

## Results

![Target, original matcher, and the improved matcher](docs/before_after.jpg)

*Left: target. Middle: the original color matcher. Right: better color matching, no near repeats and some recoloring. This is older than the [family photo options](#family-photos).*

Eight photos (`analysis/targets.py`), 16 px cells, 200-photo codebook, each target left out of its own codebook. Every number is the average over the eight.

These were measured before the [family photo options](#family-photos) existed. "Defaults" in this section means the defaults of that time, the row in bold: one tile per photo, a grid that depends on the photo's size, and no overlay.

- **color near / far**: Lab color error after a small / large blur, like looking from close by / from far away. Lower is better.
- **structure**: SSIM on blurred greyscale, are the shapes still there? Higher is better.
- **detail**: SSIM with hardly any blur, do patterns *inside* tiles line up? Higher is better; always low for a mosaic.
- **above / near**: % of cells with the same tile directly above / already placed within 2 cells. Lower is better.
- **tile change**: how far tiles were recolored, in Lab. Recoloring lowers color error almost automatically, so read those two together.

| setting | color near | color far | structure | detail | above % | near % | tile change |
|---|---|---|---|---|---|---|---|
| **Original look**, color | 13.1 | 11.2 | 0.782 | 0.224 | 12.0 | 51.4 | 0.0 |
| Original look, embedding (layer4, 224 px) | 20.3 | 16.7 | 0.437 | 0.137 | 10.6 | 54.9 | 0.0 |
| Original look, hybrid (threshold 3000) | 13.7 | 11.7 | 0.759 | 0.221 | 12.4 | 52.5 | 0.0 |
| color + 2-D avoidance | 13.9 | 12.0 | 0.758 | 0.220 | 0.0 | 0.0 | 0.0 |
| color + Lab | 11.3 | 9.2 | 0.726 | 0.211 | 12.9 | 56.6 | 0.0 |
| color + variety 0.25 | 13.7 | 11.9 | 0.759 | 0.219 | 8.5 | 43.6 | 0.0 |
| color + shift 0.3 | 9.6 | 8.0 | 0.820 | 0.233 | 12.0 | 51.4 | 4.3 |
| color + shift 0.5 | 7.4 | 5.9 | 0.841 | 0.239 | 12.0 | 51.4 | 7.0 |
| 2-D + Lab | 12.0 | 10.0 | 0.695 | 0.208 | 0.0 | 0.0 | 0.0 |
| 2-D + Lab + variety 0.1 | 12.2 | 10.1 | 0.687 | 0.204 | 0.0 | 0.0 | 0.0 |
| 2-D + RGB + variety 0.1 + shift 0.3 | 10.2 | 8.6 | 0.794 | 0.229 | 0.0 | 0.0 | 4.6 |
| **Defaults then**: 2-D + Lab + variety 0.1 + shift 0.3 | 8.9 | 7.1 | 0.755 | 0.218 | 0.0 | 0.0 | 4.2 |
| defaults, but shift 0.5 | 7.0 | 5.3 | 0.795 | 0.227 | 0.0 | 0.0 | 6.8 |
| defaults, embedding layer1 at 224 px | 10.9 | 9.2 | 0.724 | 0.256 | 0.0 | 0.0 | 5.5 |
| defaults, embedding layer4 at 224 px | 15.5 | 12.7 | 0.559 | 0.153 | 0.0 | 0.0 | 7.8 |
| defaults, hybrid layer1 at 224 px, threshold 3000 | 9.1 | 7.3 | 0.758 | 0.229 | 0.0 | 0.0 | 4.3 |
| defaults, hybrid layer1 at 64 px, percentile 70 | 9.8 | 8.1 | 0.743 | 0.240 | 0.0 | 0.0 | 4.9 |
| defaults, hybrid layer1 at 64 px, percentile 85 | 9.4 | 7.6 | 0.750 | 0.232 | 0.0 | 0.0 | 4.6 |
| defaults, hybrid layer1 at 64 px, percentile 95 | 9.0 | 7.3 | 0.756 | 0.226 | 0.0 | 0.0 | 4.3 |

All 33 settings, including every layer and input size, are in [docs/results.md](docs/results.md).

**What helped**

- **2-D avoidance** removed near repeats completely (51% → 0%) for a small loss in color and structure.
- **Color shift** improved color, structure and detail together. The cost is that tiles are no longer exactly your photos. 0.5 scores better than 0.3 and changes them more.
- **Lab** lowered color error clearly, and looks better: dark hills stay dark instead of turning green.

**What did not help, or had a cost**

- **Lab lowers the structure score.** It spends more of its effort on getting the hue right and less on brightness, and structure only looks at brightness. `--color-space rgb` is the better choice if shapes matter more to you than color.
- **Variety** makes every score slightly worse. It is on at a low 0.1 because it breaks up visible grid patterns, which none of these scores measure.
- **Embeddings do not beat color.** Embedding-only is worse than color-only on color and structure at every layer and size. The best hybrid (layer1 at 224 px) ties on structure, is slightly better on detail and slightly worse on color. Embedding-only with layer1 has the best detail of all (0.26), so there is some real signal there, but it costs too much color.
- **The defaults are a trade, not a win everywhere.** Compared with the original look, color error and repeats are much lower, but structure (0.782 → 0.755) and detail (0.224 → 0.218) are slightly lower too.

The table can be rebuilt with:

```bash
python -m mosaica.analysis.feature_store codebook tree_road lake aerial trees_up robin whale sunset flowers   # slow, once
python -m mosaica.analysis.evaluate
```

It needs the 201 photos in `examples/photos/`, which are not in the repository.

### Family photos

The defaults are meant for a gift made from a few dozen family photos. They were chosen on eight portraits, couples and groups, each made from the same customer's 50 photos:

- **7 crops per photo** give the matcher more colors to choose from. They do not cut through faces, if the [face detection](#face-detection) is installed.
- **The grid comes from the faces** in the target (`--tiles-across auto`), not from the photo's size.
- **Random fill order** removes the stripes of repeated tiles in plain areas.
- **Color shift 0.45 and overlay 0.2** make faces clearer. The cost is that every tile is tinted.

The smallest important face becomes about 16 tiles wide, because a face needs about 15 to be recognisable. But there are never fewer than 100 or more than 120 tiles across. Tiny faces in the background are ignored, and without any face it is 100. Faces that would still be less than 15 tiles wide, as in most group photos, get 2 x 2 smaller tiles in place of each one. The choice, the reason and the size of a tile in print are shown:

```
[grid] 120 tiles across, the most: the smallest important face is 8% of the picture's width, which makes it 10 tiles wide
[grid] one tile is 3.5 mm wide on an A3 print and 3.4 mm on a print 16 inches wide
[grid] 4 faces would be less than 15 tiles wide, so there the tiles are half as wide
```

If even the small tiles are too big for a face, a message says how much closer to crop the photo, or how many tiles a larger print would need.

`--larger-tiles` lets the grid go down to 60 tiles across. The photos in the tiles are then easier to see, but the portraits and couples in the tests became coarser. A number, such as `--tiles-across 80`, always wins.

### Order and large photos

Give a JSON file with the photos in order, and star the important ones:

```json
[
  {"file": "wedding.jpg", "starred": true},
  {"file": "first day at school.jpg"},
  {"file": "holiday.jpg"}
]
```

```bash
python -m mosaica.cli --mode photo --target in.jpg --output out.png --codebook-dir photos/ \
    --output-tile-width 64 --photo-list photos.json --numbered-preview numbers.jpg
```

Each starred photo is drawn from its original file, centered on its faces, with its real colors and no overlay. It is about 5% as wide as the picture (`--large-photos`), rounded to whole cells and at least 3 x 3. The large photos go in reading order, in lines from left to right and top to bottom. They are spread over the picture, and go where their colors fit within that. They keep a third of a face's width away from every head in the target, hair included, and stay 2 cells away from the edges and 3 from each other. If not all of them fit, they all become a little smaller. If even 3 x 3 cells is too big, the run says which ones stay normal tiles. `--numbered-preview` saves a separate small picture that shows where each one went.

**Every photo appears at least once**, and a large one counts. Photos that never fit best are added as a whole, not as a close crop, where they change the colors least, but not on a face in the target. If there are more photos than room, the run says so before it starts drawing, leaves out the last ones in the order, and tells how many tiles across would be enough.

Without a list, photos are ordered by the date they were taken, then by file name, with 2 before 10. The run says which way was used.

### Prints

```bash
python -m mosaica.cli --mode photo --target in.jpg --output print.png --codebook-dir photos/ --print-size A3 --bleed 3
```

This saves `print.png` and `print.pdf`, both sRGB, at the exact size: A4, A3, 12x18 or 16x24 inches, or your own, such as `300x400mm` or `10x14in`. It also saves `print_crop.jpg`, before the drawing starts.

- **Shape.** If the photo's shape does not match the paper, part of it is cropped away, but never through a face, and no important face is lost. The preview shows what is left. If that is not possible, or with `--fit border`, the whole photo is used with a white border.
- **Bleed** is a strip that the print shop cuts off. It comes on top of the paper's size, and the PDF says where to cut. No starred photo lies in it.
- **Detail.** Tiles and starred photos are made from the original files for this size. The run reports their printed size in mm, and names originals with fewer than 150 pixels per inch.
- **Too large?** If the computer has too little free memory, the run stops before it starts and says what would work.

To try everything on one family's photos, put `main.jpg`, a folder `photos` and maybe `photos.json` in a folder outside this project, and run:

```bash
python -m mosaica.printing.real_test D:\mosaica_private
```

It makes an A3 print and an A4 test sheet with the same face at its real size with 60, 100 and 120 tiles across. Everything made from the photos, also the cache, stays inside that folder.

Measurements and tradeoffs: [docs/family_results.md](docs/family_results.md). For the looks from before, see [Usage](#usage).

### Which ResNet layer?

Cells are 16 px, so at the usual 224 px input the CNN sees a 14x enlargement, mostly blur. Speed on a laptop CPU (i7-7500U, no GPU):

| layer | cells/s at 224 px | cells/s at 64 px |
|---|---|---|
| layer1 | 29 | 344 |
| layer2 | 21 | 242 |
| layer3 | 15 | 186 |
| layer4 | 13 | 109 |

layer1 won on color and structure at both sizes. Early layers react to edges and colors, which a tiny crop still has; later layers look for objects and textures, which it does not. The default is layer1 at 64 px: in the hybrid it scores almost the same as 224 px and is about 12 times faster. Embedding-only does gain from 224 px (near color error 10.9 instead of 13.0).

### A fixed threshold does not fit every picture

`--variance-threshold 3000` was tuned on one photo. On the eight targets it sends between 0.1% (robin, sunset) and 64% (trees seen from below) of the cells to the CNN. `--variance-percentile 95` takes the busiest 5% of whatever picture it gets, and `--variance-floor 300` stops it from calling part of a flat picture busy. Of 70, 85 and 95, the default 95 gave the best balance: lower values gained a little detail but lost more color accuracy.

### Why there is no fine-tuning

The plan was to fine-tune an embedding model if embeddings or the hybrid beat color-only matching. They did not. Going deeper into the network made results worse, and fine-tuning mostly reshapes those deep, object-recognizing layers. At this cell size, average color carries nearly all the useful information. The one place embeddings helped a little, detail inside tiles, came from layer1, the layer closest to plain edges and colors. Bigger cells could change this conclusion; that has not been tested.

## A real bug: hybrid matching, calibrated against the wrong data

> **Historical numbers.** Everything in this section was measured before the batching fix, with the original matcher, layer4 at 224 px and a different target photo. It has not been rerun. The bug changed tile choices, not the variance measurements or the routing counts.

**The problem.** Pure embedding matching, tested on a real photo (autumn foliage over a lake, with a boat), produced a checkerboard-like artifact across smooth regions — water, sky. Cause: each codebook tile is a whole photo shrunk down, carrying its own internal composition (its own sky corner, its own light/dark split). Color matching happened to find genuinely flat-colored source photos for flat target regions, which blend seamlessly regardless of internal layout. Embedding matching, sensitive to texture, picked photos whose *edges* resembled the target's edges — and tiling many such photos together stacked their shared internal compositions into a visible, repeating pattern that had nothing to do with the target.

**First fix attempt.** Built `HybridMatcher`: route each cell to color or embedding matching based on that cell's own pixel variance — flat cells (low variance) to color, textured cells (high variance) to embedding. Shipped with `variance_threshold=300.0`, calibrated against synthetic solid-color test tiles (variance = exactly 0 for a flat square).

**It didn't work.** Running it on the real photo produced visually the same checkerboard artifact as pure embedding matching — no improvement.

**Diagnosis.** Rather than guess a new number, measured the real per-cell variance distribution directly across the actual target image (63,140 cells at 16×16):

| percentile | variance |
|---|---|
| p25 | 266.6 |
| p50 (median) | 1,117.2 |
| p75 | 2,260.4 |
| p95 | 4,707.8 |

At `threshold=300`, only ~26% of cells in the whole image — and only ~51% of the water region specifically — routed to color matching. Real photos have baseline pixel variance from JPEG compression, ripple shading, and sensor noise that a perfectly flat synthetic test square doesn't; a threshold calibrated on the latter badly underestimated the former. With roughly half the water region's cells still routing to embedding, and alternating cell-by-cell between "smooth color pick" and "high-contrast embedding pick," the checkerboard artifact was structurally guaranteed regardless of whether any individual pick was reasonable in isolation.

**Fix.** Raised the default to `variance_threshold=3000.0` — chosen so ~85% of the whole image's cells route to color matching, concentrating embedding matching on genuinely high-variance regions.

**Result, measured before and after on the same crops:**

| Region | threshold=300 | threshold=3000 |
|---|---|---|
| Water | Checkerboard artifact, unreadable | Smooth — matches pure color-matcher quality |
| Boat | Nearly swallowed by noise | Silhouette clearly legible |
| Branch/foliage | Texture-aware (correct) | Unchanged — still texture-aware (correct) |

**Compounding fix: batching.** Embedding matching was also calling the CNN once per grid cell — one forward pass per image, serially. Added the batched inference path described above.

**Combined measured result**, real 4928×3280 target, 201-photo codebook:

| | Before | After |
|---|---|---|
| Generation time | ~2–3 hours (estimated: unbatched, threshold=300) | **~5 minutes** |
| Cells routed to embedding (CNN) | up to 100% | 9,676 / 63,140 (15.3%) |
| Cells routed to color (cheap) | as low as 0% | 53,464 / 63,140 (84.7%) |

The routing split predicted from the variance measurement *before* the fixed version was ever run (84.7% color / 15.3% embedding) matched the actual measured split (84.68% / 15.32%) almost exactly — the ~30x speedup comes from two compounding effects: ~85% fewer cells need the CNN at all, and the ones that do run in efficient batches instead of one at a time.

**Takeaway:** a smarter matching signal (texture-aware embeddings) can make specific outputs *worse*, not better, if it's applied somewhere it shouldn't be — and the fix for a "matcher A vs matcher B" trade-off often isn't picking a winner, it's routing between them correctly. Also: calibrate thresholds against real data, not synthetic test cases that don't share the real data's noise characteristics.

## Design notes vs. the reference project

[worldveil/photomosaic](https://github.com/worldveil/photomosaic) matches on flattened, resized pixel vectors via `faiss` — still fundamentally color/position data, just higher-resolution than a single average — and spreads near-duplicate logic across several top-level scripts (`mosaic.py`, `video.py`, `interactive.py`, `make_gif.py`).

This project differs on purpose:
- One pipeline with pluggable Renderer/Matcher pieces, not parallel scripts per feature.
- Real CNN feature embeddings (Phase 3), capturing texture/shape/structure — not achievable with flattened pixel vectors alone.
- A hybrid matcher that routes between color and embedding matching per-cell, rather than committing to one matching strategy for the whole image — something neither the reference project nor a naive embedding-only approach does.
- Content-hash-based caching from the start, for both tiles and features.
- Batched inference tested to be output-preserving, not just faster.

## Usage

Run everything from the folder that *contains* `mosaica/`.

```bash
pip install -r mosaica/requirements.txt

# color-block mode
python -m mosaica.cli --mode color --target in.jpg --output out.png --tile-width 10 --tile-height 10

# photo mode: a grid that fits the faces, each tile drawn 64 px wide with detail from your photos
python -m mosaica.cli --mode photo --target in.jpg --output out.png --codebook-dir photos/ --output-tile-width 64

# photo mode, hybrid: color for flat cells, embeddings for busy ones
python -m mosaica.cli --mode photo --target in.jpg --output out.png --codebook-dir photos/ --matcher hybrid

# the look from before the family photo options: whole photos, a grid from the photo's size, no overlay
python -m mosaica.cli --mode photo --target in.jpg --output out.png --codebook-dir photos/ \
    --crops 1 --no-faces --tiles-across 0 --fill-order rows --color-shift 0.3 --overlay 0 --no-every-photo

# the very first look, from before any of these options existed
python -m mosaica.cli --mode photo --target in.jpg --output out.png --codebook-dir photos/ \
    --crops 1 --no-faces --tiles-across 0 --fill-order rows --color-shift 0 --overlay 0 --no-every-photo \
    --color-space rgb --avoid-radius 0 --variety 0
```

| flag | default | meaning |
|---|---|---|
| `--tile-width`, `--tile-height` | 16 | size of one cell in pixels; with `--tiles-across 0` this decides how many tiles there are |
| `--output-tile-width` | cell size | draw each cell this wide, with detail from the original photos |
| `--max-output-megapixels` | 100 | stop if the output would be larger than this |
| `--tiles-across` | auto | make the mosaic this many tiles wide, whatever the size of the target; `auto` chooses 100 to 120 from the faces in it (see [Family photos](#family-photos)); 0 makes one tile for every `--tile-width` pixels |
| `--larger-tiles` | off | with `auto`: allow down to 60 tiles across instead of 100 |
| `--split-faces`, `--no-split-faces` | only with `auto` | 2 x 2 smaller tiles in place of each one, on faces that would be less than 15 tiles wide |
| `--enlargement` | 1 | with `--tiles-across 0`: enlarge the target first, for more tiles |
| `--crops` | 7 | cut up to this many tiles from each photo, 1 to 7: the whole photo, then closer crops |
| `--photo-list` | none | JSON file with the photos in order; starred ones are drawn large (see [Order and large photos](#order-and-large-photos)) |
| `--print-size` | none | `A4`, `A3`, `12x18`, `16x24` (inches) or your own size: make a PNG and a PDF for it (see [Prints](#prints)) |
| `--orientation`, `--fit` | auto, crop | with `--print-size`: `portrait` or `landscape`; `border` keeps the whole photo |
| `--dpi`, `--bleed`, `--border` | 300, 0, 10 | with `--print-size`: pixels per inch; mm of bleed; smallest width in mm of a white border |
| `--large-photos` | 5 | with `--photo-list`: width of a starred photo in percent of the picture's width |
| `--numbered-preview` | none | with `--photo-list`: also save a small copy with numbers on the large photos |
| `--soft-order` | 0 | 0 to 1: how strongly early photos go to the left and late ones to the right; costs quality |
| `--every-photo`, `--no-every-photo` | on | use every photo at least once, even if its colors never fit best |
| `--no-faces` | off | do not look for faces, so tiles can cut through them, and `--tiles-across auto` cannot use them |
| `--matcher` | color | `color`, `embedding` or `hybrid` |
| `--color-space` | lab | compare average colors in `lab` or `rgb` |
| `--avoid-radius` | 2 | no repeats within this many cells; 0 uses `--avoid-repeat-within` and needs `--fill-order rows` |
| `--avoid-repeat-within` | 6 | with radius 0: no repeats within the last N tiles |
| `--variety` | 0.1 | choose randomly among tiles up to 10% worse than the best |
| `--fill-order` | random | `random` chooses tiles in a shuffled order, which breaks up rows of repeats in plain areas; or `rows` |
| `--seed` | 0 | seed for `--variety` and `--fill-order random` |
| `--color-shift` | 0.45 | recolor tiles 45% of the way towards the cell's color |
| `--overlay` | 0.2 | 0 to 0.3: blend this much of the target over the finished mosaic |
| `--embedding-layer` | layer1 | ResNet-18 stage: `layer1` to `layer4` |
| `--embedding-input-size` | 64 | size cells are resized to for the CNN |
| `--variance-percentile` | 95 | hybrid: the busiest 5% of cells use embeddings |
| `--variance-floor` | 300 | hybrid: the automatic cutoff never goes below this |
| `--variance-threshold` | off | hybrid: use this exact cutoff instead |
| `--batch-size` | 128 | cells per CNN call; affects speed and memory only |

In color mode, `--tiles-across` and `--overlay` are 0 unless you give them, so it still makes flat blocks of `--tile-width` pixels.

After a hybrid run, the routing stats show how many cells went each way and the cutoff that was used.

### Photos from phones

`core/photo.py` opens every photo, for tiles, targets and the web page:

- **Rotation.** Phones save many photos sideways with a note saying how to turn them. The note is applied.
- **Colors.** Photos with an embedded color profile, such as Display P3 from iPhones, are converted to sRGB.
- **Formats.** JPEG, PNG, WebP, BMP and HEIC/HEIF.

Damaged files, photos with a side under 100 pixels and copies are skipped, and the run says why:

```
[codebook] usable photos: 50, skipped: 3
  - IMG-20240531-WA0007.jpg: the same picture as IMG_9345636.jpg
  - broken.jpg: it is damaged: part of the picture is missing
  - preview.jpg: too small to look good (64 x 48 pixels; each side needs at least 100)
```

A photo that was saved again or made smaller, for example by WhatsApp, counts as the same photo, and the largest file is used. Different shots from one photo shoot stay separate. Two shots from a fixed camera where almost nothing moved can be taken for copies; cropped, turned or recolored copies are not noticed.

### Face detection

Download the model once. It is 230 KB, comes from OpenCV's own collection, the [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), and its checksum is checked:

```bash
python -m mosaica.faces.fetch_model
```

It finds faces from about 1% of the picture's width, in about 0.2 seconds per photo on a laptop, and the answers are cached. It can miss faces that lie on their side, are half hidden, or are seen from the side in the dark. Without the model or OpenCV, a message says what is missing and everything else works as before.

### Web page

```bash
python -m mosaica.web.app
```

Then open <http://127.0.0.1:5000> in a browser on the same computer.

1. Choose the main photo, and add up to 200 tile photos (JPEG, PNG, WebP, BMP or HEIC). Files that cannot be used and copies of the same photo are left out, and the page says why.
2. Star the photos that must be large. Change the order by dragging, or with the ↑ and ↓ buttons.
3. Choose the print size, normal or larger tiles, how strongly the main photo shows on top, and the size of the starred photos. Everything else is under "Advanced".
4. Make a preview, then the print file. The preview has fewer pixels, but the same tiles in the same places. Tile sizes in mm and warnings about faces and photo quality are shown with it.

**Privacy.** The page only listens on 127.0.0.1, so other computers cannot reach it, and it refuses requests from other web sites. Each mosaic has its own folder with a random name, which holds the photos, thumbnails, faces, cached tiles and results. File names from the browser are only shown, never used as a path, and the browser is told not to keep copies. "Delete everything" deletes that folder, also while a mosaic is being made.

| option | default | meaning |
|---|---|---|
| `--delete-after HOURS` | 24 | delete a mosaic and all its photos this long after the last change, also after a restart or a crash |
| `--jobs-dir FOLDER` | `mosaica_jobs` in the temporary folder | where the photos are kept |
| `--port` | 5000 | |

**Limits** (at the top of `web/jobs.py` and `web/photos.py`): 50 MB and 60 million pixels per file; 200 photos and 2 GB per mosaic; 8 GB and 20 mosaics in total; 1 GB of the disk stays free. Photos are opened one at a time. One mosaic is made at a time, in a separate program that can be stopped at once.

Good to know:

- While the server is not running, nothing can be deleted. What is too old is deleted at the next start.
- Deleting is normal deleting: special software may still recover files from the disk. Files you downloaded are yours to delete.
- There is no login. Other people who use this computer at the same time can open the page, but not your mosaic without its random name.

### Inspecting embeddings directly

```bash
python -m mosaica.examples.inspect_embedding path/to/photo.jpg
python -m mosaica.examples.inspect_embedding path/to/photo1.jpg path/to/photo2.jpg   # compare two
```

### Building a codebook from free stock photos

```bash
python -m mosaica.examples.fetch_codebook_images --query "nature" --count 200 --out-dir photos
```

Requires a free [Pexels API key](https://www.pexels.com/api/), set as `PEXELS_API_KEY` or in a `.env` file. A `manifest.json` in the folder records where each photo came from.

The family photos used to test the gift product (about 250, 50 MB, not in the repository) come from a fixed list of searches plus three sets showing the same family:

```bash
python -m mosaica.examples.fetch_codebook_images --test-photos   # into examples/test_photos/
python -m mosaica.analysis.family_targets                        # contact sheet of the 8 targets and the customer set
```

Searches can return different photos later. These photos are for testing and demos only, not for training a model.

## Tests

From the folder that contains `mosaica/`:

```bash
python -m mosaica.tests.test_smoke      # whole pipeline, including the real CNN
python -m mosaica.tests.test_batching   # batching never changes the result
python -m mosaica.tests.test_options    # avoidance, variety, color shift, tile size, tiles across, overlay, threshold, defaults
python -m mosaica.tests.test_crops      # several tiles from one photo, random fill order
python -m mosaica.tests.test_metrics    # quality scores on cases with known answers
python -m mosaica.tests.test_jobs       # web page: private folders, limits, deletion, uploads
python -m mosaica.tests.test_web        # web page: the whole way, stopping, deleting, a crash
python -m mosaica.tests.test_order      # order from a list, dates or names
python -m mosaica.tests.test_copies     # photos that were saved again count as one
python -m mosaica.tests.test_every_photo    # each photo is used, and what happens with too many
python -m mosaica.tests.test_soft_order     # early photos to the left, late ones to the right
python -m mosaica.tests.test_printing       # paper, crop, border, exact size of the PNG and the PDF
python -m mosaica.tests.test_large_photos   # starred photos: places, drawing, tiles around them
python -m mosaica.tests.test_photos     # rotation, color profiles, HEIC, bad files, old caches
python -m mosaica.tests.test_faces      # face detection, on drawn faces
python -m mosaica.tests.test_grid_plan  # the number of tiles, chosen from the faces
python -m mosaica.tests.test_small_tiles # smaller tiles on small faces
python -m mosaica.tests.test_fetch      # the Pexels downloader, without using the internet
python -m mosaica.tests.test_family_targets   # fixed photo lists, face boxes, compared settings
```

No pytest needed. Only `test_smoke` uses the CNN weights, and only `test_faces` the face model. They skip those tests if the files are missing, so check that the output does not say `SKIPPED`.

## Requirements

```
pillow
pillow-heif
numpy
scipy
opencv-python-headless
python-dotenv
requests
torch
torchvision
flask
```

- `torch` and `torchvision` are only needed for the `embedding` and `hybrid` matchers. Color mode, and photo mode with `--matcher color`, work without them.
- `opencv-python-headless` (version 5 or newer) is only needed for face detection.
- `python-dotenv` and `requests` are only needed by `examples/fetch_codebook_images.py`.
- `flask` is only needed by the web page.

## Photo credits

The demo photos come from [Pexels](https://www.pexels.com) and are only used to test and show the program. Main photos: [the family on the bench](https://www.pexels.com/photo/a-happy-family-sitting-on-a-wooden-bench-while-smiling-at-the-camera-8297498/) by RDNE Stock project, [the newlyweds](https://www.pexels.com/photo/a-happy-newlyweds-7777910/) by ICARO ROGENYS, [the couple with garlands](https://www.pexels.com/photo/traditional-indian-engagement-couple-portrait-outdoors-39625024/) by Akshay Patil, and [the smiling woman](https://www.pexels.com/photo/smiling-woman-in-vibrant-traditional-attire-37038761/) by Bakarii_photography. The tiles are made from 50 more Pexels photos by several photographers.
