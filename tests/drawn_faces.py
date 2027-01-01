"""
Draws simple faces, so that the tests need no photos of real people. The face
detection takes them for real ones.
"""

from PIL import Image, ImageDraw, ImageFilter

BACKGROUND = (90, 120, 140)
HAIR = (40, 28, 22)


def drawn_face(width, skin=(224, 178, 148)):
    """A face with hair, `width` pixels wide and 1.3 times as high."""
    image = Image.new("RGB", (400, 520), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.ellipse((20, 0, 380, 470), fill=HAIR)
    draw.ellipse((50, 60, 350, 500), fill=skin)
    draw.pieslice((40, 10, 360, 260), 180, 360, fill=HAIR)  # hair over the forehead
    for x in (135, 265):  # brow, white of the eye, pupil, eyelid
        draw.arc((x - 45, 185, x + 45, 245), 200, 340, fill=HAIR, width=12)
        draw.ellipse((x - 32, 228, x + 32, 262), fill=(250, 250, 250))
        draw.ellipse((x - 15, 230, x + 15, 260), fill=(50, 32, 24))
        draw.arc((x - 34, 224, x + 34, 268), 190, 350, fill=(30, 20, 18), width=6)
    shade = tuple(int(0.72 * channel) for channel in skin)
    draw.polygon([(200, 250), (178, 345), (222, 345)], fill=shade)  # nose
    draw.ellipse((172, 325, 228, 358), fill=shade)
    draw.ellipse((140, 385, 260, 430), fill=(170, 70, 70))  # mouth
    draw.line((145, 406, 255, 406), fill=(90, 30, 30), width=5)
    return image.filter(ImageFilter.GaussianBlur(5)).resize((width, round(1.3 * width)), Image.LANCZOS)


def picture_with_faces(size, faces, background=BACKGROUND):
    """faces: a list of (left, top, width) or (left, top, width, skin color), in pixels."""
    picture = Image.new("RGB", size, background)
    for left, top, width, *skin in faces:
        picture.paste(drawn_face(width, *skin), (left, top))
    return picture
