from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np


def _image_object(pixels: np.ndarray, extra: bytes = b"") -> bytes:
    """Lossless PDF image object for (height, width, channels) uint8 data."""
    height, width, channels = pixels.shape
    # PNG "Up" row filter: smooth shading compresses much better as row differences.
    rows = pixels.reshape(height, -1)
    filtered = np.full((height, rows.shape[1] + 1), 2, dtype=np.uint8)
    filtered[0, 1:] = rows[0]
    filtered[1:, 1:] = rows[1:] - rows[:-1]
    data = zlib.compress(filtered.tobytes())
    space = b"/DeviceRGB" if channels == 3 else b"/DeviceGray"
    return (
        b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s"
        b" /BitsPerComponent 8 /Filter /FlateDecode"
        b" /DecodeParms << /Predictor 15 /Colors %d /BitsPerComponent 8 /Columns %d >>"
        b"%s /Length %d >>\nstream\n%s\nendstream"
        % (width, height, space, channels, width, extra, len(data), data)
    )


def write_pdf(path: str | Path, pixels: np.ndarray, dpi: float) -> None:
    """Write an RGB or RGBA uint8 image as a single-page PDF.

    The image is stored losslessly. Pillow's PDF writer would use JPEG, which leaves
    visible artifacts around sharp edges on a plain background.
    """
    height, width, channels = pixels.shape
    page_w, page_h = width * 72 / dpi, height * 72 / dpi
    content = b"q %.4f 0 0 %.4f 0 0 cm /Im0 Do Q" % (page_w, page_h)
    has_alpha = channels == 4

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.4f %.4f] /Contents 4 0 R"
        b" /Resources << /XObject << /Im0 5 0 R >> >> >>" % (page_w, page_h),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        _image_object(pixels[..., :3], b" /SMask 6 0 R" if has_alpha else b""),
    ]
    if has_alpha:
        objects.append(_image_object(pixels[..., 3:]))
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    Path(path).write_bytes(out)
