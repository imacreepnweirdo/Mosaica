"""
How good is the face detection? Compares it with the faces marked by hand in
the 8 family targets, and draws all found faces into a contact sheet of the
customer's photos, to look for missed and false ones by eye.

    python -m mosaica.analysis.face_check

The contact sheets go to results/family/faces/.
"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mosaica.analysis.family_eval import FACE_BOXES, FAMILY_DIR
from mosaica.analysis.family_targets import CUSTOMER_PHOTOS, FAMILY_TARGETS, photo_path
from mosaica.analysis.targets import CACHE_DIR
from mosaica.core.photo import open_photo
from mosaica.faces.detector import Face, faces_in_file, shared_part


def compare(marked, found):
    """
    marked: person -> box marked by hand. found: list of detected faces.
    Returns (person -> the detected face or None, detected faces that are nobody).
    """
    matches, left_over = {}, list(found)
    for person, box in marked.items():
        box = Face(*box)
        best = max(left_over, key=lambda face: shared_part(face, box), default=None)
        if best is not None and shared_part(best, box) >= 0.5:
            left_over.remove(best)
        else:
            best = None
        matches[person] = best
    return matches, left_over


def write_report():
    lines = ["| target | marked by hand | found | missed | false | found width / marked width |", "|---" * 6 + "|"]
    for name, marked in FACE_BOXES.items():
        matches, false = compare(marked, faces_in_file(photo_path(FAMILY_TARGETS[name]), CACHE_DIR))
        missed = [person for person, face in matches.items() if face is None]
        widths = [face.width / Face(*marked[person]).width for person, face in matches.items() if face]
        lines.append(f"| {name} | {len(marked)} | {len(widths)} | {', '.join(missed) or '-'} | {len(false) or '-'} | "
                     f"{np.mean(widths):.2f} |")
    return "\n".join(lines)


def draw_sheet(photo_ids, path, columns=6, size=250):
    """Small copies of the photos with a box around every face that was found."""
    rows = -(-len(photo_ids) // columns)
    sheet = Image.new("RGB", (columns * size, rows * size), "white")
    for i, photo_id in enumerate(photo_ids):
        photo = open_photo(photo_path(photo_id))
        faces = faces_in_file(photo_path(photo_id), CACHE_DIR, photo)
        photo.thumbnail((size - 6, size - 22))
        draw = ImageDraw.Draw(photo)
        for left, top, right, bottom in faces:
            draw.rectangle((left * photo.width, top * photo.height, right * photo.width, bottom * photo.height),
                           outline="lime", width=2)
        x, y = i % columns * size, i // columns * size
        sheet.paste(photo, (x, y + 16))
        ImageDraw.Draw(sheet).text((x + 2, y), f"{photo_id}: {len(faces)}", fill="black",
                                   font=ImageFont.load_default(size=13))
    sheet.save(path, quality=90)


def main():
    print(write_report())
    folder = os.path.join(FAMILY_DIR, "faces")
    os.makedirs(folder, exist_ok=True)
    for name, photo_ids in [("targets", list(FAMILY_TARGETS.values())), ("customer", CUSTOMER_PHOTOS)]:
        path = os.path.join(folder, f"{name}.jpg")
        draw_sheet(photo_ids, path)
        print("saved", path)


if __name__ == "__main__":
    main()
