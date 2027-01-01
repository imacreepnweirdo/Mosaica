"""
Check that every photo is used at least once, without doing harm.

    python -m mosaica.tests.test_every_photo
"""

import contextlib
import io
import os
import tempfile

import numpy as np
from PIL import Image

from mosaica.analysis.metrics import repeat_scores
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_config
from mosaica.faces.detector import Face
from mosaica.faces.grid_plan import cells_on_faces
from mosaica.tests.test_crops import colorful_photo

FACE = Face(0.4, 0.3, 0.6, 0.7)


def make(folder, name, batch_size=128, **options):
    config = MosaicConfig("photo", os.path.join(folder, "target.png"), os.path.join(folder, "out.png"),
                          tile_width=8, tile_height=8, codebook_dir=os.path.join(folder, name), use_cache=False,
                          use_faces=False, target_faces=(FACE,), **options)
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        renderer = build_renderer(config)
        picture = run_config(config, renderer, batch_size=batch_size)
    return renderer, np.asarray(picture), printed.getvalue()


def test_every_photo(folder):
    """Ten photos whose colors are nowhere in the target are added, off the face, without near repeats."""
    plain, _, _ = make(folder, "photos", every_photo=False, tiles_across=30)
    never = {name for name, count in plain.photo_counts() if count == 0}
    assert len(never) >= 10

    renderer, picture, printed = make(folder, "photos", tiles_across=30)
    assert min(count for _, count in renderer.photo_counts()) >= 1
    assert f"{len(never)} photos that matched no cell best were added" in printed
    assert repeat_scores(renderer.photo_grid())["repeat_near"] == 0

    before, after = plain.photo_grid(), renderer.photo_grid()
    assert (before != after).sum() == len(never), "each added photo changes one cell"
    added = [renderer.tile_at[column, row] for row, column in np.argwhere(before != after)]
    assert all(tile == renderer.photo_of.index(renderer.photo_of[tile]) for tile in added), "the whole photo, no close crop"
    on_face = cells_on_faces(30, 20, [FACE], 1 / 30, 1 / 20)
    assert not (before != after)[on_face].any()

    _, other, _ = make(folder, "photos", batch_size=7, tiles_across=30)
    assert np.array_equal(picture, other)
    print("test_every_photo: OK")


def test_the_limit(folder):
    """As many photos as cells away from the face: all fit. One photo more than that: it says so first."""
    count = len(os.listdir(os.path.join(folder, "photos")))
    for across, rows in ((9, 6), (6, 4)):
        places = across * rows - int(cells_on_faces(across, rows, [FACE], 1 / across, 1 / rows).sum())
        renderer, _, printed = make(folder, "photos", tiles_across=across)
        missing = sum(uses == 0 for _, uses in renderer.photo_counts())
        if count <= places:
            assert missing == 0 and "too many" not in printed
        else:
            assert 0 < missing <= count - places
            assert printed.index("too many photos") < printed.index("cells ("), "before drawing starts"
            assert len(np.unique(renderer.photo_grid())) == count - missing
    print("test_the_limit: OK")


def test_few_photos(folder):
    """One or three photos cannot avoid repeats, but must still work."""
    for name, count in (("one", 1), ("three", 3)):
        renderer, _, _ = make(folder, name, tiles_across=30)
        assert len(renderer.photos) == count and min(uses for _, uses in renderer.photo_counts()) >= 1
    print("test_few_photos: OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        Image.linear_gradient("L").resize((480, 320)).convert("RGB").save(os.path.join(folder, "target.png"))
        for name, count in (("photos", 40), ("one", 1), ("three", 3)):
            os.makedirs(os.path.join(folder, name))
            for seed in range(count):
                photo = colorful_photo(seed)
                if seed % 3 == 0 and count == 40:  # bright pink: far from every grey in the target
                    photo = Image.blend(photo, Image.new("RGB", photo.size, (255, 0, 200)), 0.8)
                photo.save(os.path.join(folder, name, f"{seed}.png"))
        test_every_photo(folder)
        test_the_limit(folder)
        test_few_photos(folder)
    print("\nAll every-photo tests passed.")
