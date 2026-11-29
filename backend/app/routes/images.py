import io
import re
import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError
from sqlmodel import Session, select

from .. import config
from ..db import get_session
from ..export.render import render_annotated
from ..schemas import ImageOut, ImagePatch, UploadError, UploadResult
from ..tables import Annotation, Image, Label
from .common import annotation_counts, image_or_404, project_or_404

router = APIRouter(prefix="/api", tags=["images"])

# Stored as uploaded: browsers can show them.
ALLOWED_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}
# Accepted and converted to 8-bit PNG (browsers cannot show them): TIFF is common for medical,
# microscopy and satellite images; GIF for documents and screenshots (first frame only).
CONVERTED_FORMATS = {"TIFF", "GIF"}
# 16-bit / 32-bit / float pixels (medical, microscopy, depth): stretched to 8-bit for display + models.
HIGH_BIT_MODES = {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}


def _to_8bit(img: PILImage.Image) -> PILImage.Image:
    """High bit-depth grey image -> 8-bit grey, contrast-stretched between the 0.5th and 99.5th
    percentile (a fixed /256 would leave e.g. 12-bit medical scans almost black)."""
    arr = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return PILImage.fromarray((np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))  # uint8 2-D -> mode "L"


def image_out(image: Image, count: int) -> ImageOut:
    return ImageOut(
        id=image.id,  # type: ignore[arg-type]
        project_id=image.project_id,
        filename=image.filename,
        width=image.width,
        height=image.height,
        status=image.status,  # type: ignore[arg-type]
        annotation_count=count,
    )


def _store_upload(data: bytes) -> tuple[str, int, int]:
    """Validate and save one image. Returns (stored_name, width, height).

    EXIF orientation is baked into the pixels so browser display, model input
    and stored coordinates all agree.
    """
    with PILImage.open(io.BytesIO(data)) as probe:
        fmt = probe.format
        if fmt not in ALLOWED_FORMATS and fmt not in CONVERTED_FORMATS:
            raise ValueError(f"unsupported format {fmt}; use JPEG, PNG, WEBP, BMP, TIFF or GIF")
        probe.load()
        oriented = ImageOps.exif_transpose(probe)
        if fmt in CONVERTED_FORMATS or oriented.mode in HIGH_BIT_MODES:
            # Browser-friendly 8-bit PNG, same size, so stored coordinates stay valid.
            img = _to_8bit(oriented) if oriented.mode in HIGH_BIT_MODES else oriented
            if img.mode not in ("L", "RGB", "RGBA"):
                img = img.convert("RGBA" if "A" in img.getbands() or "transparency" in img.info else "RGB")
            stored_name = f"{uuid.uuid4().hex}.png"
            img.save(config.IMAGES_DIR / stored_name, format="PNG")
            return stored_name, img.width, img.height
        stored_name = f"{uuid.uuid4().hex}{ALLOWED_FORMATS[fmt]}"
        path = config.IMAGES_DIR / stored_name
        if oriented is probe:
            path.write_bytes(data)
        else:
            save_kwargs = {"quality": 95} if fmt in ("JPEG", "WEBP") else {}
            oriented.save(path, format=fmt, **save_kwargs)
        return stored_name, oriented.width, oriented.height


@router.post("/projects/{project_id}/images", response_model=UploadResult, status_code=201)
def upload_images(project_id: int, files: list[UploadFile] = File(...), db: Session = Depends(get_session)):
    project_or_404(db, project_id)
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    uploaded: list[ImageOut] = []
    errors: list[UploadError] = []
    for f in files:
        name = f.filename or "upload"
        data = f.file.read(limit + 1)
        if len(data) > limit:
            errors.append(UploadError(filename=name, error=f"file larger than {config.MAX_UPLOAD_MB} MB"))
            continue
        try:
            stored_name, width, height = _store_upload(data)
        except (UnidentifiedImageError, PILImage.DecompressionBombError, ValueError, OSError) as exc:
            errors.append(UploadError(filename=name, error=str(exc) or "not a valid image"))
            continue
        image = Image(project_id=project_id, filename=name, stored_name=stored_name, width=width, height=height)
        db.add(image)
        db.commit()
        db.refresh(image)
        uploaded.append(image_out(image, 0))
    return UploadResult(uploaded=uploaded, errors=errors)


@router.get("/projects/{project_id}/images", response_model=list[ImageOut])
def list_images(project_id: int, db: Session = Depends(get_session)):
    project_or_404(db, project_id)
    images = db.exec(select(Image).where(Image.project_id == project_id).order_by(Image.id)).all()  # type: ignore[arg-type]
    counts = annotation_counts(db, [i.id for i in images if i.id is not None])
    return [image_out(i, counts.get(i.id, 0)) for i in images]  # type: ignore[arg-type]


@router.get("/images/{image_id}", response_model=ImageOut)
def get_image(image_id: int, db: Session = Depends(get_session)):
    image = image_or_404(db, image_id)
    return image_out(image, annotation_counts(db, [image_id]).get(image_id, 0))


@router.get("/images/{image_id}/file")
def image_file(image_id: int, db: Session = Depends(get_session)):
    image = image_or_404(db, image_id)
    return FileResponse(config.IMAGES_DIR / image.stored_name)


@router.get("/images/{image_id}/rendered")
def image_rendered(image_id: int, db: Session = Depends(get_session)):
    """The image as JPEG with its saved annotations drawn on, as a download."""
    image = image_or_404(db, image_id)
    anns = db.exec(select(Annotation).where(Annotation.image_id == image_id)
                   .order_by(Annotation.created_at)).all()  # type: ignore[arg-type]
    labels = {l.id: l for l in db.exec(select(Label).where(Label.project_id == image.project_id)).all()}
    data = render_annotated(config.IMAGES_DIR / image.stored_name, image, list(anns), labels)
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(image.filename).stem)[:80] or "image"
    return Response(data, media_type="image/jpeg",
                    headers={"Content-Disposition": f'attachment; filename="{stem}_annotated.jpg"'})


@router.patch("/images/{image_id}", response_model=ImageOut)
def patch_image(image_id: int, body: ImagePatch, db: Session = Depends(get_session)):
    image = image_or_404(db, image_id)
    image.status = body.status
    db.add(image)
    db.commit()
    db.refresh(image)
    return image_out(image, annotation_counts(db, [image_id]).get(image_id, 0))


@router.delete("/images/{image_id}", status_code=204)
def delete_image(image_id: int, db: Session = Depends(get_session)):
    image = image_or_404(db, image_id)
    for ann in db.exec(select(Annotation).where(Annotation.image_id == image_id)).all():
        db.delete(ann)
    db.delete(image)
    db.commit()
    (config.IMAGES_DIR / image.stored_name).unlink(missing_ok=True)
