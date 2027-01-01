"""
Check how the number of tiles is chosen from the faces in the target.

    python -m mosaica.tests.test_grid_plan

The faces are made up, so neither the face model nor photos of people are needed.
"""

import contextlib
import io
import os
import tempfile
from unittest.mock import patch

from PIL import Image

from mosaica import cli
from mosaica.core.config import MosaicConfig, build_renderer
from mosaica.core.pipeline import run_config
from mosaica.faces import detector
from mosaica.faces.detector import Face
from mosaica.faces.grid_plan import choose_tiles_across, tile_sizes_in_print


def face(width, left=0.1):
    """width: as a part of the picture's width."""
    return Face(left, 0.2, left + width, 0.2 + width)


def test_choose_tiles_across():
    for widths, across, words in [
            ([0.2], 80, "80 tiles across: the smallest important face is 20% of the picture's width, which makes it 16"),
            ([0.3, 0.16], 100, "which makes it 16 tiles wide"),  # the smaller one decides
            ([0.5], 60, "60 tiles across, the fewest"),
            ([0.09, 0.08], 120, "120 tiles across, the most"),
            ([0.2, 0.03], 80, "20%"),  # the tiny one is somebody in the background
            ([], 100, "no face was found")]:
        found = choose_tiles_across([face(width) for width in widths])
        assert found[0] == across and words in found[1], (widths, found)
    assert choose_tiles_across(None) == (100, "100 tiles across: faces were not looked for")
    print("test_choose_tiles_across: OK")


def test_tile_sizes_in_print():
    """A3 is 297 x 420 mm, and the picture must fit on it; 16 inches are 406.4 mm."""
    for size, across, on_a3, on_wide_print in [
            ((3000, 4000), 100, 2.97, 4.064),  # as wide as the page
            ((1000, 2000), 100, 2.10, 4.064),  # very tall: as high as the page, 210 mm wide
            ((4000, 3000), 120, 3.30, 3.387)]:  # the page is turned; 297 mm high and 396 mm wide
        found = tile_sizes_in_print(*size, across)
        assert abs(found[0] - on_a3) < 0.005 and abs(found[1] - on_wide_print) < 0.005, (size, found)
    print("test_tile_sizes_in_print: OK")


def test_command_line(folder):
    """auto follows the faces, a number always wins, and the choice is printed."""
    target, output = os.path.join(folder, "target.png"), os.path.join(folder, "out.png")
    Image.linear_gradient("L").resize((320, 240)).convert("RGB").save(target)

    def tiles_across(*flags, faces):
        """Make a mosaic. Returns how many tiles wide it became, and what was printed."""
        with patch.object(detector, "find_faces", return_value=faces) as look, \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            cli.main(["--mode", "color", "--target", target, "--output", output, "--tile-width", "8",
                      "--tile-height", "8", "--no-cache", *flags])
        return Image.open(output).width // 8, printed.getvalue(), look.call_count

    across, printed, _ = tiles_across("--tiles-across", "auto", faces=[face(0.2)])
    assert across == 80 and "the smallest important face is 20%" in printed
    assert "mm wide on an A3 print and 5.1 mm on a print 16 inches wide" in printed, printed
    assert tiles_across("--tiles-across", "auto", faces=[])[0] == 100
    assert tiles_across("--tiles-across", "auto", faces=None)[0] == 100, "without the face model"

    across, printed, looked = tiles_across("--tiles-across", "50", faces=[face(0.2)])
    assert across == 50 and looked == 0 and "50 tiles across, as asked" in printed
    across, printed, looked = tiles_across("--tiles-across", "auto", "--no-faces", faces=[face(0.2)])
    assert across == 100 and looked == 0 and "faces were not looked for" in printed

    for flags, words in [(("--tiles-across", "many"), "invalid"), (("--tiles-across", "-2"), "must be auto"),
                         (("--tiles-across", "auto", "--enlargement", "2"), "--enlargement only works"),
                         (("--tiles-across", "auto", "--target", "missing.png"), "could not be found")]:
        with contextlib.redirect_stderr(io.StringIO()) as message:
            try:
                tiles_across(*flags, faces=[])
            except SystemExit:
                assert words in message.getvalue(), message.getvalue()
            else:
                raise AssertionError(f"{flags} should be refused")
    print("test_command_line: OK")


def test_without_a_plan(folder):
    """run_config() makes the plan itself if nobody did before, so auto works everywhere."""
    config = MosaicConfig("color", os.path.join(folder, "target.png"), os.path.join(folder, "out.png"),
                          tiles_across="auto", use_cache=False)
    with patch.object(detector, "find_faces", return_value=[face(0.2)]), contextlib.redirect_stdout(io.StringIO()):
        assert run_config(config, build_renderer(config)).width == 80 * 16
    print("test_without_a_plan: OK")


if __name__ == "__main__":
    test_choose_tiles_across()
    test_tile_sizes_in_print()
    with tempfile.TemporaryDirectory() as folder:
        test_command_line(folder)
        test_without_a_plan(folder)
    print("\nAll grid plan tests passed.")
