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
# Saved patterns must not take over a new image (user: after saving a pattern, "the AI marks
# everything as that"). Two guards at search time, on top of the saved cut-off:
SAVE_FRAC = 0.3 + 0.5 * SAVE_STRICTNESS  # where auto_threshold put the saved cut-off between bg and top
MATCH_FRAC = 0.7  # search cut-off: 70 % of the way from background level to a perfect match
NEAR_BEST = 0.6   # in one image, keep matches at least 60 % as strong (above the cut) as its best one


def _owl():
    try:
        return registry.get_owl()
    except registry.ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


def _learn(owl, image: Image, example: np.ndarray) -> tuple[list[float], float, float]:
    """(embedding, threshold, top) of the object in `example` (xyxy pixels) on `image`."""
    patches, _, _ = owl.embed(image.id, config.IMAGES_DIR / image.stored_name)
    query = owl_lib.select_query(patches, example)  # ValueError: no model box on the object
    threshold = owl_lib.auto_threshold(patches, query, example, SAVE_STRICTNESS)
    scores = owl_lib.score_patches(patches, query)
    top = float(scores[owl_lib.box_iou(patches["boxes"], example) >= 0.5].max(initial=scores.max()))
    return [float(v) for v in query], threshold, max(top, threshold + 1e-3)


def _xyxy(geometry: dict) -> np.ndarray:
    if "points" in geometry:
        pts = np.asarray(geometry["points"], dtype=np.float32).reshape(-1, 2)
        return np.array([*pts.min(axis=0), *pts.max(axis=0)], dtype=np.float32)
    g = geometry
    return np.array([g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]], dtype=np.float32)


@router.post("/patterns", response_model=PatternOut, status_code=201)
def create_pattern(body: PatternCreate, db: Session = Depends(get_session)):
    """Remember the marked object under its label's name. Several examples per name are kept and
    searched together as their average (prototype); different angles / colours help.
    The same mark saved again updates its pattern (no second copy)."""
    image = image_or_404(db, body.image_id)
    label = db.get(Label, body.label_id)
    if label is None or label.project_id != image.project_id:
        raise HTTPException(404, "label not found in this project")
    if body.box is not None:
        b = body.box
        example = np.array([b.x, b.y, b.x + b.w, b.y + b.h], dtype=np.float32)
    else:
        example = _xyxy({"points": body.polygon})
    if example[2] <= example[0] or example[3] <= example[1]:
        raise HTTPException(400, "marked object has no area")

    try:
        embedding, threshold, top = _learn(_owl(), image, example)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    pattern = None
    if body.annotation_id:
        pattern = db.exec(select(Pattern).where(Pattern.annotation_id == body.annotation_id)).first()
    if pattern is None:
        pattern = Pattern(name="", embedding=[], threshold=0.0, top=0.0, annotation_id=body.annotation_id)
    pattern.name, pattern.embedding, pattern.threshold, pattern.top = label.name.strip(), embedding, threshold, top
    pattern.source_project_id, pattern.source_image_id = image.project_id, image.id
    pattern.box = [float(v) for v in example]
    db.add(pattern)
    db.commit()
    db.refresh(pattern)
    return pattern


MOVED_PX = 2.0  # a mark edge moved more than this: the pattern is learned again from the new box


def refresh_for_image(db: Session, image: Image) -> int:
    """Re-save the patterns made from marks on this image after those marks changed.

    Renamed mark (other label): the pattern takes the new name. Moved / resized mark: the look is
    learned again from the new box (needs OWLv2; without it only the name follows). A deleted mark
    keeps its pattern (it is the user's teaching; ✕ in the panel forgets it). Never raises: a
    pattern problem must not block saving the annotations. Returns the number of patterns updated.
    """
    from ..tables import Annotation  # local: keeps this module's imports small

    marks = {a.id: a for a in db.exec(select(Annotation).where(Annotation.image_id == image.id)).all()}
    if not marks:
        return 0
    linked = db.exec(select(Pattern).where(Pattern.annotation_id.in_(list(marks)))).all()  # type: ignore[union-attr]
    updated = 0
    for p in linked:
        mark = marks[p.annotation_id]  # type: ignore[index]
        label = db.get(Label, mark.label_id)
        box = _xyxy(mark.geometry)
        renamed = label is not None and label.name.strip() != p.name
        moved = p.box is None or float(np.abs(box - np.asarray(p.box, dtype=np.float32)).max()) > MOVED_PX
        if not renamed and not moved:
            continue
        if renamed:
            p.name = label.name.strip()  # type: ignore[union-attr]
        if moved:
            try:
                p.embedding, p.threshold, p.top = _learn(registry.get_owl(), image, box)
                p.box = [float(v) for v in box]
            except (registry.ModelUnavailable, ValueError):
                pass  # keep the old look; the name change (if any) still applies
        db.add(p)
        updated += 1
    if updated:
        db.commit()
    return updated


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


def strict_cut(saved_threshold: float, top: float) -> float:
    """The search cut-off: MATCH_FRAC of the way from the background level to the example's score.
    The background level is recovered from the saved cut-off (saved at SAVE_FRAC of that way), so
    patterns saved earlier get the stricter cut too."""
    bg = (saved_threshold - SAVE_FRAC * top) / (1.0 - SAVE_FRAC)
    return float(bg + MATCH_FRAC * (top - bg))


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
        cut = strict_cut(threshold, top)
        matches = owl_lib.detect_like(patches, query, cut)
        if not matches:
            continue
        # Relative to this image's best match: one real Xbox plus many dark boxes that only half
        # look like it -> the half-alike ones are dropped.
        best = max(score for _, score in matches)
        floor = cut + NEAR_BEST * (best - cut)
        for xyxy, score in matches:
            if score >= floor:
                found.append((group[0].name, xyxy, shown_score(score, cut, top)))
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
