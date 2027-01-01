"""
Plans a print: the paper, and which part of the photo goes on it.

Two words printers use:
- Bleed: a strip around the page that is printed and then cut off. Cutting is
  never exact, and without a bleed a thin white line could stay at the edge.
- Trim size: the page after cutting, so the size the customer gets.

All sizes here are in mm, except where it says pixels.
"""

import re
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from mosaica.faces.detector import head
from mosaica.faces.grid_plan import important_faces

MM_PER_INCH = 25.4
PAPERS = {"A4": (210, 297), "A3": (297, 420), "12x18": (12 * 25.4, 18 * 25.4), "16x24": (16 * 25.4, 24 * 25.4)}
SHORTEST_SIDE, LONGEST_SIDE = 50, 2000
STEPS = 200  # how many places for the crop to try


@dataclass
class PrintLayout:
    paper: tuple  # trim size: (width, height)
    bleed: float  # at each edge, comes on top of the paper's size
    dpi: int
    crop: tuple  # the part of the photo that is used: (left, top, right, bottom) in its pixels
    mosaic: tuple  # size of the mosaic on the page; with a border it is smaller than the page
    has_border: bool
    messages: list = field(default_factory=list)

    def pixels(self, mm):
        return round(mm / MM_PER_INCH * self.dpi)

    @property
    def page_pixels(self):
        """(width, height) of the whole file, with the bleed."""
        return tuple(self.pixels(side + 2 * self.bleed) for side in self.paper)

    @property
    def mosaic_pixels(self):
        return tuple(self.pixels(side) for side in self.mosaic) if self.has_border else self.page_pixels

    @property
    def cut_off(self):
        """The part of the mosaic's width and height that is cut off at each edge."""
        return (0, 0) if self.has_border else tuple(self.bleed / (side + 2 * self.bleed) for side in self.paper)


def paper_size(text):
    """"A3", "12x18" (inches), or a size of your own such as "300x400mm" or "10x14in" -> (short, long) side."""
    for name, size in PAPERS.items():
        if text.lower() in (name.lower(), name + "in"):
            return size
    found = re.fullmatch(r"([\d.]+)x([\d.]+)(mm|cm|in)", text.lower().replace(" ", ""))
    try:
        unit = {"mm": 1, "cm": 10, "in": MM_PER_INCH}[found[3]]
        size = sorted(float(found[i]) * unit for i in (1, 2))
    except (TypeError, ValueError):
        raise ValueError(f"unknown print size {text!r}: use {', '.join(PAPERS)}, or your own such as 300x400mm or 10x14in")
    if size[0] < SHORTEST_SIDE or size[1] > LONGEST_SIDE:
        raise ValueError(f"a print must be from {SHORTEST_SIDE} to {LONGEST_SIDE} mm on each side")
    return tuple(size)


def choose_crop(photo_size, faces, shape, cut_off):
    """
    The biggest part of the photo with this shape (width / height) that cuts
    through no face and loses no important one. Returns its box in pixels, or
    None if there is none. It stays as near to the middle as it can.

    cut_off: see PrintLayout. Faces must not be in that strip either.
    """
    width, height = photo_size
    crop_width = min(width, round(height * shape))
    crop_height = min(height, round(width / shape))
    strip_x, strip_y = cut_off[0] * crop_width, cut_off[1] * crop_height

    def lost_part(face, left, top):
        """0 if the box is completely in the print, 1 if it is completely outside."""
        box = face.left * width, face.top * height, face.right * width, face.bottom * height
        seen_width = min(box[2], left + crop_width - strip_x) - max(box[0], left + strip_x)
        seen_height = min(box[3], top + crop_height - strip_y) - max(box[1], top + strip_y)
        seen = max(0, seen_width) * max(0, seen_height)
        return 1 - seen / ((box[2] - box[0]) * (box[3] - box[1]))

    important = important_faces(faces)
    choices = []
    for step in range(STEPS + 1):
        left, top = (round(step / STEPS * room) for room in (width - crop_width, height - crop_height))
        lost = {face: lost_part(face, left, top) for face in faces}
        if all(part < 0.001 or (part > 0.999 and face not in important) for face, part in lost.items()):
            hair_lost = sum(lost_part(head(face), left, top) > 0.001 for face in important)
            choices.append((hair_lost, abs(step / STEPS - 0.5), (left, top, left + crop_width, top + crop_height)))
    return min(choices)[2] if choices else None


def plan_print(photo_size, faces, paper, orientation="auto", fit="crop", bleed=0.0, border=10.0, dpi=300):
    """
    photo_size: (width, height) in pixels. faces: a list of Face, or None if nobody looked for them.
    paper: from paper_size(). orientation: "portrait", "landscape", or "auto" = like the photo.
    fit: "crop" fills the page with a part of the photo. "border" keeps the whole photo, with white around it.
    border: the white is at least this wide.
    """
    width, height = photo_size
    if orientation == "auto":
        orientation = "landscape" if width > height else "portrait"
    page = tuple(sorted(paper, reverse=orientation == "landscape"))
    messages = [f"{page[0]:.0f} x {page[1]:.0f} mm, {orientation}, at {dpi} dots per inch"
                + (f", plus {bleed:g} mm bleed at each edge" if bleed else "")]

    if fit == "crop":
        full = [side + 2 * bleed for side in page]
        crop = choose_crop(photo_size, faces or [], full[0] / full[1], [bleed / side for side in full])
        if crop:
            lost = 1 - (crop[2] - crop[0]) * (crop[3] - crop[1]) / (width * height)
            messages.append(f"{100 * lost:.0f}% of the photo is cropped away so that it fills the page"
                            + ("; faces were not looked for, so check the preview" if faces is None else
                               ", and no face is cut" if faces else ""))
            return PrintLayout(page, bleed, dpi, crop, page, False, messages)
        messages.append("filling the page would cut off a face, so the whole photo is used, with a white border. "
                        "Another paper size or orientation may fit better")

    room = [side - 2 * border for side in page]
    if min(room) <= 0:
        raise ValueError(f"a border of {border:g} mm leaves no room for the mosaic")
    scale = min(room[0] / width, room[1] / height)
    mosaic = width * scale, height * scale
    sides = [(page[i] - mosaic[i]) / 2 for i in (0, 1)]
    messages.append(f"the mosaic is {mosaic[0]:.0f} x {mosaic[1]:.0f} mm, with a white border of {sides[0]:.0f} mm "
                    f"at the sides and {sides[1]:.0f} mm above and below")
    return PrintLayout(page, bleed, dpi, (0, 0, width, height), mosaic, True, messages)


def crop_preview(photo, layout, longest_side=1200):
    """The photo with everything dark that will not be on the print. With a border: the page as it will look."""
    if layout.has_border:
        scale = longest_side / max(layout.paper)
        page = Image.new("RGB", tuple(round(scale * side) for side in layout.paper), "white")
        small = photo.resize([round(scale * side) for side in layout.mosaic], Image.LANCZOS)
        page.paste(small, ((page.width - small.width) // 2, (page.height - small.height) // 2))
        ImageDraw.Draw(page).rectangle((0, 0, page.width - 1, page.height - 1), outline="grey")
        return page

    scale = longest_side / max(photo.size)
    small = photo.resize([round(scale * side) for side in photo.size], Image.LANCZOS)
    left, top, right, bottom = (scale * side for side in layout.crop)
    strip_x, strip_y = layout.cut_off[0] * (right - left), layout.cut_off[1] * (bottom - top)
    kept = [round(side) for side in (left + strip_x, top + strip_y, right - strip_x, bottom - strip_y)]
    preview = small.point(lambda value: value // 4)
    preview.paste(small.crop(kept), kept[:2])
    ImageDraw.Draw(preview).rectangle((kept[0], kept[1], kept[2] - 1, kept[3] - 1), outline="yellow", width=3)
    return preview
