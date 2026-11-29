"""Saved patterns: remember how a marked object looks ("xbox") and suggest it in any project.

No training: a pattern is the OWLv2 query embedding of one marked example, the same vector
"find alike" uses. Every image opened later is scored against the saved patterns, so an object
the detectors have no class for is still suggested once the user has marked it one time.
"""

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select

from .. import config
from ..db import get_session
from ..inference import owl as owl_lib
from ..inference import registry
from ..schemas import PatternCreate, PatternOut
from ..tables import Image, Label, Pattern
from .common import image_or_404

router = APIRouter(prefix="/api", tags=["patterns"])

SAVE_STRICTNESS = 0.4  # a bit looser than find alike's default: other images differ more than the example's own
SAME_MATCH_IOU = 0.5   # two matches of one name on the same object: keep the better one
SAME_MATCH_INSIDE = 0.6  # ...also when one lies mostly inside the other (a button inside the controller)
SCORE_FLOOR = 0.4      # score shown at the match cut-off; a match as good as the example shows 1.0


def _owl():
    try:
        return registry.get_owl()
    except registry.ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/patterns", response_model=PatternOut, status_code=201)
def create_pattern(body: PatternCreate, db: Session = Depends(get_session)):
    """Remember the marked object under its label's name. Several examples per name are kept and
    searched together as their average (prototype); different angles / colours help."""
    image = image_or_404(db, body.image_id)
    label = db.get(Label, body.label_id)
    if label is None or label.project_id != image.project_id:
        raise HTTPException(404, "label not found in this project")
    if body.box is not None:
        b = body.box
        example = np.array([b.x, b.y, b.x + b.w, b.y + b.h], dtype=np.float32)
    else:
        pts = np.asarray(body.polygon, dtype=np.float32).reshape(-1, 2)
        example = np.array([*pts.min(axis=0), *pts.max(axis=0)], dtype=np.float32)
    if example[2] <= example[0] or example[3] <= example[1]:
        raise HTTPException(400, "marked object has no area")

    patches, _, _ = _owl().embed(image.id, config.IMAGES_DIR / image.stored_name)
    try:
        query = owl_lib.select_query(patches, example)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    threshold = owl_lib.auto_threshold(patches, query, example, SAVE_STRICTNESS)
    scores = owl_lib.score_patches(patches, query)
    top = float(scores[owl_lib.box_iou(patches["boxes"], example) >= 0.5].max(initial=scores.max()))
    pattern = Pattern(name=label.name.strip(), embedding=[float(v) for v in query], threshold=threshold,
                      top=max(top, threshold + 1e-3), source_project_id=image.project_id, source_image_id=image.id)
    db.add(pattern)
    db.commit()
    db.refresh(pattern)
    return pattern


@router.get("/patterns", response_model=list[PatternOut])
def list_patterns(db: Session = Depends(get_session)):
    return db.exec(select(Pattern).order_by(Pattern.name, Pattern.id)).all()  # type: ignore[arg-type]


@router.delete("/patterns/{pattern_id}", status_code=204)
def delete_pattern(pattern_id: int, db: Session = Depends(get_session)):
    pattern = db.get(Pattern, pattern_id)
    if pattern is None:
        raise HTTPException(404, "pattern not found")
    db.delete(pattern)
    db.commit()


def shown_score(score: float, threshold: float, top: float) -> float:
    """Image-query scores are not probabilities. Map the cut-off to SCORE_FLOOR and the example's
    own score to 1.0, so pattern matches sit on the same scale as the detectors' scores."""
    frac = (score - threshold) / max(top - threshold, 1e-6)
    return float(SCORE_FLOOR + (1.0 - SCORE_FLOOR) * np.clip(frac, 0.0, 1.0))


def _same_object(a: np.ndarray, b: np.ndarray) -> bool:
    """Same rule as "no double marks" (routes/ai.is_duplicate) for two boxes of one name."""
    if float(owl_lib.box_iou(a[None], b)[0]) >= SAME_MATCH_IOU:
        return True
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area_a = max(float((a[2] - a[0]) * (a[3] - a[1])), 1e-6)
    area_b = max(float((b[2] - b[0]) * (b[3] - b[1])), 1e-6)
    return inter / area_a >= SAME_MATCH_INSIDE or inter / area_b >= SAME_MATCH_INSIDE


def pattern_detections(db: Session, image: Image) -> tuple[list[dict], float]:
    """Boxes of saved patterns in this image, as detector suggestions (model "pattern").

    Returns ([], 0) when nothing is saved or OWLv2 is not installed. OWLv2 reads the image once
    (cached); each pattern then costs one matrix product.
    """
    patterns = db.exec(select(Pattern)).all()
    if not patterns:
        return [], 0.0
    try:
        owl = registry.get_owl()
    except registry.ModelUnavailable:
        return [], 0.0
    patches, _, ms = owl.embed(image.id, config.IMAGES_DIR / image.stored_name)
    # Several examples of one name become one prototype query (their average), with the average
    # cut-off and top score: the OWL-ViT few-shot recipe, and fewer stray matches than one query
    # per example.
    groups: dict[str, list[Pattern]] = {}
    for p in patterns:
        groups.setdefault(p.name.lower(), []).append(p)
    found: list[tuple[str, np.ndarray, float]] = []
    for group in groups.values():
        query = owl_lib.prototype([np.asarray(p.embedding, dtype=np.float32) for p in group])
        threshold = float(np.mean([p.threshold for p in group]))
        top = float(np.mean([p.top for p in group]))
        for xyxy, score in owl_lib.detect_like(patches, query, threshold):
            found.append((group[0].name, xyxy, shown_score(score, threshold, top)))
    found.sort(key=lambda f: -f[2])
    kept: list[tuple[str, np.ndarray, float]] = []
    for name, xyxy, score in found:  # one box per object and name: no 10 marks on one controller
        if any(k[0].lower() == name.lower() and _same_object(k[1], xyxy) for k in kept):
            continue
        kept.append((name, xyxy, score))
    out = []
    for name, xyxy, score in kept:
        x1, y1 = max(float(xyxy[0]), 0.0), max(float(xyxy[1]), 0.0)
        x2, y2 = min(float(xyxy[2]), float(image.width)), min(float(xyxy[3]), float(image.height))
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            out.append({"label": name, "class_id": -1, "score": score, "model": "pattern",
                        "box": {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}})
    return out, ms
