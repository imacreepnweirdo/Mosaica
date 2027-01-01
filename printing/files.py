"""
Saves a finished page as PNG and PDF, so that it prints at its exact size.

Both files say that their colors are sRGB. The PDF is written here and not by
Pillow, because Pillow rounds the page to whole pixels and cannot store the
color profile or the trim size that print shops ask for.
"""

import io

from PIL import ImageCms

from mosaica.printing.layout import MM_PER_INCH

POINTS_PER_MM = 72 / MM_PER_INCH  # PDF measures in points, 72 to the inch
JPEG_QUALITY = 95  # the picture inside the PDF; no difference from the PNG can be seen


def srgb_profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def save_png(page, path, dpi):
    page.save(path, dpi=(dpi, dpi), icc_profile=srgb_profile(), compress_level=3)


def save_pdf(page, path, paper, bleed):
    """paper: (width, height) of the page after cutting, in mm. page: the picture, with the bleed."""
    picture = io.BytesIO()
    page.save(picture, "JPEG", quality=JPEG_QUALITY, subsampling=0)
    picture, profile = picture.getvalue(), srgb_profile()

    width, height = ((side + 2 * bleed) * POINTS_PER_MM for side in paper)
    edge = bleed * POINTS_PER_MM
    draw = f"q {width:.4f} 0 0 {height:.4f} 0 0 cm /Picture Do Q".encode()  # stretch the picture over the page

    # A PDF is a list of numbered objects. "3 0 R" means: see object 3.
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.4f} {height:.4f}] "
         f"/BleedBox [0 0 {width:.4f} {height:.4f}] "
         f"/TrimBox [{edge:.4f} {edge:.4f} {width - edge:.4f} {height - edge:.4f}] "
         f"/Resources << /XObject << /Picture 5 0 R >> >> /Contents 4 0 R >>").encode(),
        _stream("", draw),
        _stream(f"/Type /XObject /Subtype /Image /Width {page.width} /Height {page.height} "
                "/ColorSpace [/ICCBased 6 0 R] /BitsPerComponent 8 /Filter /DCTDecode", picture),
        _stream("/N 3 /Alternate /DeviceRGB", profile),
    ]
    with open(path, "wb") as f:
        f.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        starts = []
        for number, content in enumerate(objects, start=1):
            starts.append(f.tell())
            f.write(b"%d 0 obj\n%s\nendobj\n" % (number, content))
        table = f.tell()  # where each object starts
        f.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
        for start in starts:
            f.write(b"%010d 00000 n \n" % start)
        f.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table))


def _stream(entries, data):
    return f"<< {entries} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"
