"""Learning from the user's answers, per project, without training.

Every "Is this a …?" answer is already logged (proposal_accepted / proposal_rejected, with the
suggestion's label and score; a Rename also has renamed_from). From those answers this module
derives two per-project rules that the editor applies to new suggestions:

1. A score bar per label: the cut-off that best separates the scores the user said Yes to from
   the ones the user said No to. Many No's at a score push the bar above it; a label the user
   always accepts becomes "trusted" and is marked without asking.
2. Name corrections: when the user renamed X to Y at least twice (and Y is the most common fix
   for X), later X suggestions arrive named Y.

It is feedback-driven adaptation on top of frozen models (no weights change), in the spirit of a
reward signal, and it is per project: answers in one project do not change another.
Events after the last "feedback_reset" count; the reset itself is an event (undoable by design:
nothing is deleted).
"""

from collections import Counter, defaultdict

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlmodel import Session, select

from ..db import get_session
from ..tables import Event, utcnow
from .common import image_or_404, project_or_404

router = APIRouter(prefix="/api", tags=["feedback"])

MIN_ANSWERS = 3   # a rule needs at least this many answers for the label (one misclick changes nothing)
MIN_NO = 2        # ...and at least this many No's to raise a bar
TRUST_YES = 5     # this many Yes and no No: the label is trusted (marked without asking)
MIN_RENAMES = 2   # a name correction needs this many identical renames


class LabelRule(BaseModel):
    accepted: int
    rejected: int
    min_score: float | None = None  # suggestions of this label below it are not shown
    trusted: bool = False           # marked without asking (when the label is a project label)
    trust_score: float | None = None  # ...from this score (lowest score the user accepted)


class FeedbackOut(BaseModel):
    labels: dict[str, LabelRule]   # key: label name, lower case
    renames: dict[str, str]        # detector name (lower case) -> the name the user uses
    answers: int


def best_cutoff(yes: list[float], no: list[float]) -> float:
    """Score cut-off that classifies the most answers right (Yes >= cut, No < cut).
    Ties go to the lowest such cut, so as few good suggestions as possible are hidden."""
    # Also a cut just above the highest No: with only No answers, everything up to it is hidden.
    candidates = sorted(set(yes + no) | ({max(no) + 1e-6} if no else set()))
    best, best_right = 0.0, -1
    for c in candidates:
        right = sum(s >= c for s in yes) + sum(s < c for s in no)
        if right > best_right:
            best, best_right = c, right
    return best


def learn(events: list[Event]) -> FeedbackOut:
    yes: dict[str, list[float]] = defaultdict(list)
    no: dict[str, list[float]] = defaultdict(list)
    fixes: dict[str, Counter] = defaultdict(Counter)
    answers = 0
    for e in events:
        p = e.payload or {}
        label = str(p.get("label", "")).strip()
        if not label or p.get("auto"):  # auto-added boxes are not the user's answer
            continue
        score = float(p.get("score") or 0.0)
        answers += 1
        if e.kind == "proposal_rejected":
            no[label.lower()].append(score)
        elif p.get("renamed_from"):  # right box, wrong name: a name fix, not a score signal
            fixes[str(p["renamed_from"]).strip().lower()][label] += 1
        else:
            yes[label.lower()].append(score)

    labels: dict[str, LabelRule] = {}
    for name in set(yes) | set(no):
        y, n = yes.get(name, []), no.get(name, [])
        rule = LabelRule(accepted=len(y), rejected=len(n))
        if len(y) + len(n) >= MIN_ANSWERS and len(n) >= MIN_NO:
            cut = best_cutoff(y, n)
            rule.min_score = cut if cut > 0 else None
        if len(y) >= TRUST_YES and not n:
            rule.trusted, rule.trust_score = True, min(y)
        labels[name] = rule

    renames = {}
    for src, counts in fixes.items():
        target, count = counts.most_common(1)[0]
        if count >= MIN_RENAMES and target.lower() != src:
            renames[src] = target
    return FeedbackOut(labels=labels, renames=renames, answers=answers)


def _answers_since_reset(db: Session, project_id: int) -> list[Event]:
    rows = db.exec(select(Event).where(Event.project_id == project_id,
                                       Event.kind.in_(["proposal_accepted", "proposal_rejected", "feedback_reset"]))  # type: ignore[attr-defined]
                   .order_by(Event.ts, Event.id)).all()  # type: ignore[arg-type]
    last_reset = max((i for i, e in enumerate(rows) if e.kind == "feedback_reset"), default=-1)
    return list(rows[last_reset + 1:])


@router.get("/projects/{project_id}/feedback", response_model=FeedbackOut)
def get_feedback(project_id: int, db: Session = Depends(get_session)):
    """What the AI learned from this project's Yes / No / Rename answers."""
    project_or_404(db, project_id)
    return learn(_answers_since_reset(db, project_id))


class Rejection(BaseModel):
    label: str
    box: dict[str, float]  # x, y, w, h in image pixels


@router.get("/images/{image_id}/rejections", response_model=list[Rejection])
def get_rejections(image_id: int, db: Session = Depends(get_session)):
    """Suggestions the user said No to on this image (label + box), so "Look again" never offers the
    same label at the same spot again and the next-best guess for that spot can come through."""
    image = image_or_404(db, image_id)
    out = []
    for e in _answers_since_reset(db, image.project_id):
        p = e.payload or {}
        box = p.get("box")
        if e.kind == "proposal_rejected" and e.image_id == image_id and isinstance(box, dict) and p.get("label"):
            try:
                out.append(Rejection(label=str(p["label"]), box={k: float(box[k]) for k in ("x", "y", "w", "h")}))
            except (KeyError, TypeError, ValueError):
                continue  # an old answer without a usable box
    return out


@router.post("/projects/{project_id}/feedback/reset", response_model=FeedbackOut)
def reset_feedback(project_id: int, db: Session = Depends(get_session)):
    """Forget the learned rules (answers stay in the effort log; only later answers count)."""
    project_or_404(db, project_id)
    db.add(Event(project_id=project_id, kind="feedback_reset", ts=utcnow(), payload={}))
    db.commit()
    return learn([])
