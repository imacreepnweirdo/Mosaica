"""
The fixed family photos used to test the gift product: 8 targets and one
"customer" with 50 photos.

Only the Pexels numbers are kept here. Download the photos themselves first:

    python -m mosaica.examples.fetch_codebook_images --test-photos

Then this makes a contact sheet of them, results/contact_sheet.jpg:

    python -m mosaica.analysis.family_targets
"""

import os

from PIL import Image, ImageDraw, ImageFont

from mosaica.analysis.targets import RESULTS_DIR, link_photos
from mosaica.core.photo import open_photo
from mosaica.examples.fetch_codebook_images import TEST_PHOTOS_DIR

FAMILY_TARGETS = {
    "old_man": 32995728,
    "woman_blue": 37038761,
    "baby": 27086424,
    "wedding_couple": 7777910,
    "couple_garlands": 39625024,
    "family_of_three": 9346147,  # the same people are in many of the customer's photos
    "family_bench": 8297498,
    "graduation_group": 41520075,  # the hardest one: six small faces
}

CUSTOMER_PHOTOS = [
    # the customer's own family, from one photo shoot
    9345633, 9345636, 9345661, 9345662, 9345663, 9345664, 9345666, 9345676, 9345678, 9345679,
    9346141, 9346145, 9346163, 9346171, 9346193,
    # relatives, weddings and celebrations
    38777025, 41462003, 33786883, 9633840, 12130186, 10440233, 38780985, 32683574, 35124071, 17657612,
    20518451, 38472160, 38974355, 34133846, 28977852, 28977901, 12985803, 14124346, 37627048, 35069916,
    32060316, 13273850, 36061432, 35838611, 7685990,
    # friends, a baby and a graduation
    36713424, 36729891, 27178043, 18916738,
    # no people: flowers, food, a dog and two views
    31215699, 36299859, 38770083, 18168206, 34513902, 40378679,
]


def photo_path(photo_id):
    return os.path.join(TEST_PHOTOS_DIR, f"pexels_{photo_id}.jpg")


def customer_folder(target_name):
    """A tile folder with the customer's photos, never including the target itself."""
    wanted = [f"pexels_{i}.jpg" for i in CUSTOMER_PHOTOS if i != FAMILY_TARGETS[target_name]]
    return link_photos(TEST_PHOTOS_DIR, wanted, f"customer_without_{target_name}")


def all_photos_folder(target_name):
    """A tile folder with every test photo except the target itself."""
    target_file = f"pexels_{FAMILY_TARGETS[target_name]}.jpg"
    wanted = [name for name in os.listdir(TEST_PHOTOS_DIR) if name.endswith(".jpg") and name != target_file]
    return link_photos(TEST_PHOTOS_DIR, wanted, f"family_without_{target_name}")


def draw_photos(sheet, photos, top, columns, width, height):
    """photos: list of (label, photo id). Draws rows of them and returns the y position below."""
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    for i, (label, photo_id) in enumerate(photos):
        x, y = i % columns * width, top + i // columns * height
        photo = open_photo(photo_path(photo_id))
        photo.thumbnail((width - 10, height - 30))
        sheet.paste(photo, (x + (width - photo.width) // 2, y))
        draw.text((x + width // 2, y + height - 26), label, fill="black", font=font, anchor="ma")
    return top + -(-len(photos) // columns) * height


def make_contact_sheet():
    sheet = Image.new("RGB", (1600, 2000), "white")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.load_default(size=26)

    draw.text((10, 10), "8 targets", fill="black", font=title)
    bottom = draw_photos(sheet, list(FAMILY_TARGETS.items()), 50, columns=4, width=400, height=300)
    draw.text((10, bottom + 10), f"Customer set: {len(CUSTOMER_PHOTOS)} photos", fill="black", font=title)
    customer = [(str(photo_id), photo_id) for photo_id in CUSTOMER_PHOTOS]
    bottom = draw_photos(sheet, customer, bottom + 50, columns=10, width=160, height=160)

    path = os.path.join(RESULTS_DIR, "contact_sheet.jpg")
    sheet.crop((0, 0, sheet.width, bottom)).save(path, quality=90)
    return path


if __name__ == "__main__":
    print("saved", make_contact_sheet())
