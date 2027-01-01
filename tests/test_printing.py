"""
Check the print export: paper, crop, border, exact sizes of the PNG and the PDF.

    python -m mosaica.tests.test_printing
"""

import contextlib
import io
import json
import os
import re
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageCms

from mosaica import cli
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_config
from mosaica.faces.detector import Face
from mosaica.printing import export, real_test
from mosaica.printing.export import PrintOptions, check_size, finish_print, prepare_preview, prepare_print
from mosaica.printing.files import save_pdf, save_png
from mosaica.printing.layout import crop_preview, paper_size, plan_print
from mosaica.tests.test_crops import colorful_photo, save_photos


def pdf_boxes(path):
    """Size of the page and of the trimmed page in mm, and (width, height) of the picture in pixels."""
    with open(path, "rb") as f:
        data = f.read()

    def box(name):
        left, bottom, right, top = map(float, re.search(rb"/" + name + rb" \[([^]]+)\]", data)[1].split())
        return (right - left) / 72 * 25.4, (top - bottom) / 72 * 25.4

    pixels = int(re.search(rb"/Width (\d+)", data)[1]), int(re.search(rb"/Height (\d+)", data)[1])
    assert b"/ICCBased" in data
    return box(b"MediaBox"), box(b"TrimBox"), pixels


def png_mm(path):
    with Image.open(path) as image:
        assert "sRGB" in ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(image.info["icc_profile"])))
        return tuple(pixels / dpi * 25.4 for pixels, dpi in zip(image.size, image.info["dpi"]))


def near(a, b, mm=0.1):
    return np.allclose(a, b, atol=mm)


def test_papers():
    assert paper_size("a3") == (297, 420) and near(paper_size("12x18in"), (304.8, 457.2))
    assert paper_size("400 x 300 mm") == (300, 400) and near(paper_size("10x14in"), (254, 355.6))
    for wrong in ("A9", "300x400", "0x10in", "9999x100mm", "axbmm", "1.2.3x4in"):
        try:
            paper_size(wrong)
        except ValueError:
            continue
        raise AssertionError(f"{wrong} should be refused")
    print("test_papers: OK")


def test_crop():
    """A 3000 x 1000 photo on a page that is 1.5 times as wide as high: half of the photo must go."""
    def crop(*faces, bleed=0):
        return plan_print((3000, 1000), [Face(*face) for face in faces], (200, 300), bleed=bleed)

    assert crop().crop == (750, 0, 2250, 1000), "without faces: the middle"
    left, _, right, _ = crop((0.05, 0.4, 0.15, 0.7)).crop
    assert left <= 0.04 * 3000 and right == left + 1500, "moved to the face, hair and ears included"
    layout = crop((0.05, 0.4, 0.15, 0.7), (0.8, 0.4, 0.9, 0.7))
    assert layout.has_border and layout.crop == (0, 0, 3000, 1000), "two faces too far apart: nothing is cut"
    assert near(layout.mosaic, (280, 280 / 3)) and "cut off a face" in layout.messages[1]
    # A small face in the background may be left out, but not cut in two.
    left, _, right, _ = crop((0.45, 0.3, 0.65, 0.9), (0.74, 0.1, 0.77, 0.2)).crop
    assert right <= 0.74 * 3000 or right >= 0.77 * 3000
    # With bleed, the face must also stay out of the strip that is cut off.
    layout = crop((0.0, 0.4, 0.1, 0.7), bleed=5)
    assert layout.has_border, "the face touches the edge of the photo"
    assert plan_print((3000, 1000), None, (200, 300), "portrait").paper == (200, 300)
    assert plan_print((3000, 1000), [], (200, 300), fit="border").has_border

    white = Image.new("RGB", (3000, 1000), "white")
    preview = np.asarray(crop_preview(white, crop()))
    assert (preview[200, 100] < 80).all() and (preview[200, 600] == 255).all() and (preview[200, 1100] < 80).all()
    print("test_crop: OK")


def test_files(folder):
    page = Image.new("RGB", (round(303 / 25.4 * 100), round(426 / 25.4 * 100)), (200, 30, 40))
    save_pdf(page, os.path.join(folder, "a.pdf"), (297, 420), 3)
    media, trim, pixels = pdf_boxes(os.path.join(folder, "a.pdf"))
    assert near(media, (303, 426), 0.001) and near(trim, (297, 420), 0.001) and pixels == page.size
    with open(os.path.join(folder, "a.pdf"), "rb") as f:
        data = f.read()
    table = int(re.search(rb"startxref\n(\d+)", data)[1])
    assert data[table:table + 4] == b"xref"
    for number, start in enumerate(re.findall(rb"(\d{10}) 00000 n", data), start=1):
        assert data[int(start):].startswith(b"%d 0 obj" % number)
    save_png(page, os.path.join(folder, "a.png"), 100)
    assert near(png_mm(os.path.join(folder, "a.png")), (303, 426), 0.15)
    print("test_files: OK")


def test_memory():
    check_size((3508, 4961), 300, 2_000_000_000)
    for pixels, free, words in (((9600, 14400), 1_500_000_000, "Use --dpi 540 or less"),
                                ((3508, 4961), 100_000_000, "Close other programs"),
                                ((70_000, 100), 2_000_000_000, "too long")):
        try:
            check_size(pixels, 600, free)
        except ValueError as error:
            assert words in str(error), error
        else:
            raise AssertionError(f"{pixels} should be refused")
    print("test_memory: OK")


def test_prints(folder):
    """Every pixel of the page is filled, sizes are exact, and the batch size does not matter."""
    photos = save_photos(os.path.join(folder, "photos"), 30)
    target = os.path.join(folder, "main.png")
    colorful_photo(99, (480, 320)).save(target)
    photo_list = os.path.join(folder, "photos.json")
    with open(photo_list, "w") as f:
        json.dump([{"file": name, "starred": i < 2} for i, name in enumerate(sorted(os.listdir(photos)))], f)
    face = Face(0.4, 0.3, 0.48, 0.45)

    for options in (PrintOptions("150x200mm", bleed=3, dpi=100), PrintOptions("150x200mm", fit="border", dpi=100)):
        made = {}
        for batch_size in (1, 64):
            config = MosaicConfig("photo", target, os.path.join(folder, "print.png"), tile_width=8, tile_height=8,
                                  codebook_dir=photos, photo_list=photo_list, use_cache=False, tiles_across=37,
                                  split_faces=True, color_shift=0, overlay=0)
            with patch.object(export, "faces_in_file", return_value=[face]), \
                    patch("mosaica.faces.grid_plan.find_faces", return_value=[face]), \
                    contextlib.redirect_stdout(io.StringIO()) as printed:
                config, photo, layout = prepare_print(config, options)
                renderer = build_renderer(config)
                mosaic = run_config(config, renderer, photo=photo, save=False, batch_size=batch_size)
                finish_print(mosaic, config, renderer, photo, layout)
            made[batch_size] = np.asarray(mosaic)
        assert np.array_equal(made[1], made[64])
        assert mosaic.size == layout.mosaic_pixels
        assert (made[1].max(axis=2) > 0).any(axis=0).all() and (made[1].max(axis=2) > 0).any(axis=1).all(), "no gaps"

        base = os.path.join(folder, "print")
        full = (200 + 2 * options.bleed, 150 + 2 * options.bleed)
        media, trim, pixels = pdf_boxes(base + ".pdf")
        assert near(media, full, 0.001) and near(trim, (200, 150), 0.001) and near(png_mm(base + ".png"), full, 0.3)
        assert pixels == Image.open(base + ".png").size == layout.page_pixels
        assert os.path.exists(base + "_crop.jpg")
        for large in renderer.large_photos:  # away from what is cut off
            columns, rows = renderer.grid_size
            left, right = large.column / columns, (large.column + large.size) / columns
            top, bottom = large.row / rows, (large.row + large.size) / rows
            assert min(left, 1 - right) > layout.cut_off[0] and min(top, 1 - bottom) > layout.cut_off[1]
        tile = layout.mosaic_pixels[0] / 100 * 25.4 / 37
        assert f"a normal tile is {tile:.1f} mm wide, a small one on a face {tile / 2:.1f} mm, a starred photo" \
            in printed.getvalue(), printed.getvalue()
        assert "the main photo has only" in printed.getvalue()
    return photos, target


def test_preview(folder, photos, target):
    """The small preview has the same tiles and starred photos in the same places as the print."""
    made = []
    for prepare in (prepare_preview, prepare_print):
        config = MosaicConfig("photo", target, os.path.join(folder, "print.png"), codebook_dir=photos,
                              photo_list=os.path.join(folder, "photos.json"), use_cache=False, tiles_across=40)
        with contextlib.redirect_stdout(io.StringIO()):
            config, photo, _ = prepare(config, PrintOptions("200x300mm", bleed=3, dpi=150))
            renderer = build_renderer(config)
            run_config(config, renderer, photo=photo, save=False)
        places = [(large.photo, large.column, large.row, large.size) for large in renderer.large_photos]
        made.append((renderer.tile_at, places))
        if prepare is prepare_preview:
            assert config.output_tile_size == (16, 16), "no other tiles have to be cut for it"
    assert made[0] == made[1] and len(made[0][1]) == 2
    print("test_preview: OK")


def test_command_line(folder, photos, target):
    out = os.path.join(folder, "cli.png")
    common = ["--mode", "photo", "--target", target, "--output", out, "--codebook-dir", photos, "--no-cache",
              "--no-faces", "--tiles-across", "20"]
    with contextlib.redirect_stdout(io.StringIO()):
        cli.main([*common, "--print-size", "4x6in", "--dpi", "100"])
    assert Image.open(out).size == (600, 400) and near(pdf_boxes(out[:-3] + "pdf")[0], (152.4, 101.6), 0.001)
    for flags, words in ((["--print-size", "A3", "--dpi", "5"], "--dpi must be"),
                         (["--print-size", "B3"], "unknown print size"),
                         (["--print-size", "1900x2000mm", "--dpi", "1200"], "too long"),
                         (["--print-size", "A3", "--output-tile-width", "8"], "leave out")):
        with contextlib.redirect_stderr(io.StringIO()) as message:
            try:
                cli.main([*common, *flags])
            except SystemExit:
                assert words in message.getvalue(), message.getvalue()
            else:
                raise AssertionError(f"{flags} should be refused")
    print("test_command_line: OK")


def test_real_test(folder):
    """One command, and nothing is written outside the folder's output and cache."""
    before = set(os.listdir(folder))
    start = os.getcwd()
    with tempfile.TemporaryDirectory() as elsewhere, contextlib.redirect_stdout(io.StringIO()):
        os.chdir(elsewhere)  # a file with a relative path would land here
        try:
            real_test.real_test(folder, "A4", dpi=75)
            assert os.listdir(elsewhere) == []
        finally:
            os.chdir(start)
    assert set(os.listdir(folder)) - before == {"output", "cache"}
    made = set(os.listdir(os.path.join(folder, "output")))
    assert made == {"A4.png", "A4.pdf", "A4_crop.jpg", "A4_numbered.jpg", "A4_test_sheet.png", "A4_test_sheet.pdf"}, made
    assert near(pdf_boxes(os.path.join(folder, "output", "A4_test_sheet.pdf"))[0], (297, 210), 0.001)
    try:
        real_test.find_photos(os.path.join(folder, "photos"))
    except ValueError as error:
        assert "main.jpg" in str(error)
    else:
        raise AssertionError("a folder without a main photo should be refused")
    print("test_real_test: OK")


if __name__ == "__main__":
    test_papers()
    test_crop()
    test_memory()
    with tempfile.TemporaryDirectory() as folder:
        test_files(folder)
        photos, target = test_prints(folder)
        print("test_prints: OK")
        test_preview(folder, photos, target)
        test_command_line(folder, photos, target)
        for name in ("print.png", "print.pdf", "print_crop.jpg", "a.png", "a.pdf"):
            os.remove(os.path.join(folder, name))
        test_real_test(folder)
    print("\nAll printing tests passed.")
