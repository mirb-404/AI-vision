"""Report figures: each image side by side with its FlowMark annotations, as JPEG.

Left: the original. Right: the same image with the saved marks drawn on (the app's own renderer,
app/export/render.py). A caption bar names both panels; a footer gives the file name and how many
marks came from the AI, were fixed, or were drawn by hand.
"""

import io
import re
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont
from sqlmodel import Session, select

from app import config
from app.export.render import render_annotated
from app.tables import Annotation, Image, Label

PANEL_HEIGHT = 720   # each panel is scaled to this height (px)
GAP = 16             # space between and around the panels
BAR = 44             # caption bar height
BG = (24, 24, 27)    # dark frame, matches the app's header
INK = (250, 250, 250)
MUTED = (161, 161, 170)


def _fit(img: PILImage.Image, height: int) -> PILImage.Image:
    w, h = img.size
    return img.resize((max(1, round(w * height / h)), height), PILImage.LANCZOS)


def side_by_side(db: Session, image: Image, panel_height: int = PANEL_HEIGHT) -> bytes:
    """JPEG bytes: original | annotated, with captions and a footer."""
    anns = list(db.exec(select(Annotation).where(Annotation.image_id == image.id)
                        .order_by(Annotation.created_at)).all())  # type: ignore[arg-type]
    labels = {l.id: l for l in db.exec(select(Label).where(Label.project_id == image.project_id)).all()}
    path = config.IMAGES_DIR / image.stored_name
    with PILImage.open(path) as src:
        original = _fit(src.convert("RGB"), panel_height)
    with PILImage.open(io.BytesIO(render_annotated(path, image, anns, labels))) as marked:
        annotated = _fit(marked.convert("RGB"), panel_height)

    width = GAP * 3 + original.width + annotated.width
    height = BAR + panel_height + BAR + GAP
    canvas = PILImage.new("RGB", (width, height), BG)
    canvas.paste(original, (GAP, BAR))
    canvas.paste(annotated, (GAP * 2 + original.width, BAR))

    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=17)
    draw.text((GAP, BAR / 2), "Original", fill=INK, font=title, anchor="lm")
    draw.text((GAP * 2 + original.width, BAR / 2), "FlowMark annotations", fill=INK, font=title, anchor="lm")
    by = Counter(a.source for a in anns)
    footer = (f"{image.filename}  ·  {len(anns)} mark{'' if len(anns) == 1 else 's'}: {by.get('ai', 0)} by AI, "
              f"{by.get('ai_edited', 0)} AI fixed by user, {by.get('manual', 0)} drawn by user")
    draw.text((GAP, BAR + panel_height + BAR / 2), footer, fill=MUTED, font=small, anchor="lm")

    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=90)
    return out.getvalue()


def safe_name(filename: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).stem)[:80] or "image"


def figures_zip(db: Session, images: list[Image], first: list[int], limit: int) -> bytes:
    """Zip of side-by-side figures: images in `first` (e.g. failure cases) first, then the rest
    that have annotations, at most `limit` figures."""
    order = [i for i in images if i.id in first] + [i for i in images if i.id not in first]
    with_marks = {a.image_id for a in db.exec(select(Annotation).where(
        Annotation.image_id.in_([i.id for i in images]))).all()} if images else set()  # type: ignore[union-attr]
    picked = [i for i in order if i.id in with_marks][:limit]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:  # JPEGs are already compressed
        for n, image in enumerate(picked, 1):
            tag = "failure_" if image.id in first else ""
            zf.writestr(f"{n:02d}_{tag}{safe_name(image.filename)}_side_by_side.jpg", side_by_side(db, image))
    return buf.getvalue()
