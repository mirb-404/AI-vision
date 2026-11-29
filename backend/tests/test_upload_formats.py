"""Any image domain: TIFF, GIF and 16-bit scans are accepted and stored as browser-friendly PNG."""

import io

import numpy as np
from PIL import Image


def _bytes(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_tiff_gif_and_16bit_are_converted(client):
    pid = client.post("/api/projects", json={"name": "Any domain"}).json()["id"]
    ramp = (np.arange(64 * 48, dtype=np.uint16).reshape(48, 64) * 1)  # 12-bit-like values 0..3071
    scan16 = Image.fromarray(ramp)  # uint16 -> mode "I;16"
    files = [
        ("files", ("scan.tif", _bytes(scan16, "TIFF"), "image/tiff")),
        ("files", ("scan16.png", _bytes(scan16, "PNG"), "image/png")),
        ("files", ("doc.gif", _bytes(Image.new("P", (30, 20)), "GIF"), "image/gif")),
        ("files", ("rgb.tif", _bytes(Image.new("RGB", (10, 8), (200, 10, 10)), "TIFF"), "image/tiff")),
    ]
    res = client.post(f"/api/projects/{pid}/images", files=files).json()
    assert not res["errors"], res["errors"]
    assert [(i["width"], i["height"]) for i in res["uploaded"]] == [(64, 48), (64, 48), (30, 20), (10, 8)]
    for up in res["uploaded"][:2]:
        r = client.get(f"/api/images/{up['id']}/file")
        img = Image.open(io.BytesIO(r.content))
        arr = np.asarray(img)
        # Stored as 8-bit PNG, contrast-stretched: dark and bright pixels both present (not all white).
        assert img.format == "PNG" and img.mode == "L" and arr.min() < 10 and arr.max() > 245
    assert Image.open(io.BytesIO(client.get(f"/api/images/{res['uploaded'][3]['id']}/file").content)).mode == "RGB"
