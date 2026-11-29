"""Endpoints of the reporting interface (see package docstring)."""

import os
import platform
import secrets
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse, Response
from sqlmodel import Session, select

from app import config
from app.db import get_session
from app.inference import registry
from app.routes.feedback import _answers_since_reset, learn
from app.routes.stats import project_stats, scorecard
from app.tables import Annotation, Event, Image, Label, LabelingSession, Pattern, Project

from .figures import figures_zip, safe_name, side_by_side

REPO_ROOT = Path(__file__).resolve().parents[1]


def _check_token(token: str | None = Query(default=None), x_report_token: str | None = Header(default=None)) -> None:
    expected = os.getenv("REPORT_API_TOKEN", "")
    if expected and not secrets.compare_digest(token or x_report_token or "", expected):
        raise HTTPException(401, "missing or wrong report token")


router = APIRouter(prefix="/report", tags=["report"], dependencies=[Depends(_check_token)])


# ---------------------------------------------------------------------------------------------
def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, cwd=REPO_ROOT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _participants(db: Session) -> dict[int, str]:
    """Session id -> anonymous participant code (P1, P2, ...; same name = same code)."""
    codes: dict[str, str] = {}
    out = {}
    for s in db.exec(select(LabelingSession).order_by(LabelingSession.id)).all():  # type: ignore[arg-type]
        name = (s.participant or "").strip().lower()
        if name and name not in codes:
            codes[name] = f"P{len(codes) + 1}"
        out[s.id] = codes.get(name, "-")  # type: ignore[index]
    return out


def _links(request: Request, image_id: int) -> dict[str, str]:
    base = str(request.base_url).rstrip("/")
    token = request.query_params.get("token")
    return {"file": f"{base}/api/images/{image_id}/file", "rendered": f"{base}/api/images/{image_id}/rendered",
            "side_by_side": f"{base}/report/images/{image_id}/side-by-side.jpg" + (f"?token={token}" if token else "")}


def _project_or_404(db: Session, project_id: int) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, "project not found")
    return project


# ---------------------------------------------------------------------------------------------
@router.get("/")
def index(request: Request) -> dict[str, Any]:
    """What is available here."""
    base = str(request.base_url).rstrip("/") + "/report"
    return {
        "about": "FlowMark read-only reporting interface (report_api/).",
        "endpoints": {
            f"{base}/summary.md": "everything below in one Markdown page (start here)",
            f"{base}/overview": "app version, models, AI status, test count, totals",
            f"{base}/projects": "all projects with counts",
            f"{base}/projects/{{id}}": "one project: labels, images (with links), stats, scorecard, learned rules",
            f"{base}/projects/{{id}}/annotations": "every annotation with its label name and source",
            f"{base}/projects/{{id}}/events": "effort log (participants anonymised); ?kind=... to filter",
            f"{base}/patterns": "saved patterns (names, examples, source projects)",
            f"{base}/images/{{id}}/side-by-side.jpg": "figure: original | FlowMark annotations, with captions",
            f"{base}/projects/{{id}}/figures.zip": "side-by-side figures of a project, failure cases first (?limit=12)",
        },
    }


@router.get("/overview")
def overview(db: Session = Depends(get_session)) -> dict[str, Any]:
    weights = sorted(config.MODELS_DIR.glob("*.onnx")) if config.MODELS_DIR.is_dir() else []
    tests = sum(Path(p).read_text(encoding="utf-8").count("\ndef test_")
                for p in (REPO_ROOT / "backend" / "tests").glob("test_*.py"))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git": {"commit": _git("rev-parse", "--short", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                "last_commit": _git("log", "-1", "--format=%cs %s")},
        "platform": {"python": platform.python_version(), "system": platform.platform()},
        "models": {"files": {w.name: round(w.stat().st_size / 1e6, 1) for w in weights}, "status": registry.status()},
        "backend_tests_defined": tests,
        "totals": {
            "projects": len(db.exec(select(Project)).all()),
            "images": len(db.exec(select(Image)).all()),
            "annotations": len(db.exec(select(Annotation)).all()),
            "events": len(db.exec(select(Event)).all()),
            "saved_patterns": len(db.exec(select(Pattern)).all()),
        },
    }


@router.get("/projects")
def projects(db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    out = []
    for p in db.exec(select(Project).order_by(Project.id)).all():  # type: ignore[arg-type]
        images = db.exec(select(Image).where(Image.project_id == p.id)).all()
        ids = [i.id for i in images]
        anns = db.exec(select(Annotation).where(Annotation.image_id.in_(ids))).all() if ids else []  # type: ignore[union-attr]
        out.append({"id": p.id, "name": p.name, "images": len(images),
                    "done": sum(i.status == "done" for i in images),
                    "annotations": len(anns), "by_source": dict(Counter(a.source for a in anns)),
                    "labels": [l.name for l in db.exec(select(Label).where(Label.project_id == p.id)).all()]})
    return out


@router.get("/projects/{project_id}")
def project(project_id: int, request: Request, db: Session = Depends(get_session)) -> dict[str, Any]:
    p = _project_or_404(db, project_id)
    labels = db.exec(select(Label).where(Label.project_id == project_id)).all()
    images = db.exec(select(Image).where(Image.project_id == project_id).order_by(Image.id)).all()  # type: ignore[arg-type]
    counts: dict[int, Counter] = defaultdict(Counter)
    ids = [i.id for i in images]
    for a in (db.exec(select(Annotation).where(Annotation.image_id.in_(ids))).all() if ids else []):  # type: ignore[union-attr]
        counts[a.image_id][a.source] += 1
    return {
        "project": {"id": p.id, "name": p.name, "created_at": p.created_at.isoformat()},
        "labels": [{"id": l.id, "name": l.name, "color": l.color} for l in labels],
        "images": [{"id": i.id, "filename": i.filename, "width": i.width, "height": i.height, "status": i.status,
                    "annotations": dict(counts[i.id]), **_links(request, i.id)} for i in images],  # type: ignore[index]
        "effort_stats": project_stats(project_id, db),
        "scorecard": scorecard(project_id, False, db),
        "learned_rules": learn(_answers_since_reset(db, project_id)).model_dump(),
    }


@router.get("/projects/{project_id}/annotations")
def annotations(project_id: int, db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    _project_or_404(db, project_id)
    names = {l.id: l.name for l in db.exec(select(Label).where(Label.project_id == project_id)).all()}
    images = {i.id: i.filename for i in db.exec(select(Image).where(Image.project_id == project_id)).all()}
    rows = db.exec(select(Annotation).where(Annotation.image_id.in_(list(images)))).all() if images else []  # type: ignore[union-attr]
    return [{"id": a.id, "image_id": a.image_id, "image": images.get(a.image_id), "label": names.get(a.label_id),
             "kind": a.kind, "source": a.source, "score": a.score, "geometry": a.geometry} for a in rows]


@router.get("/projects/{project_id}/events")
def events(project_id: int, kind: str | None = None, limit: int = Query(default=5000, le=50000),
           db: Session = Depends(get_session)) -> dict[str, Any]:
    _project_or_404(db, project_id)
    who = _participants(db)
    query = select(Event).where(Event.project_id == project_id)
    if kind:
        query = query.where(Event.kind == kind)
    rows = db.exec(query.order_by(Event.ts).limit(limit)).all()  # type: ignore[arg-type]
    all_kinds = Counter(e.kind for e in db.exec(select(Event).where(Event.project_id == project_id)).all())
    return {"counts_by_kind": dict(all_kinds),
            "events": [{"ts": e.ts.isoformat(), "kind": e.kind, "mode": e.mode,
                        "participant": who.get(e.session_id, "-") if e.session_id else "-",
                        "image_id": e.image_id, "payload": e.payload} for e in rows]}


@router.get("/patterns")
def patterns(db: Session = Depends(get_session)) -> list[dict[str, Any]]:
    groups: dict[str, list[Pattern]] = defaultdict(list)
    for p in db.exec(select(Pattern)).all():
        groups[p.name.lower()].append(p)
    return [{"name": g[0].name, "examples": len(g), "source_projects": sorted({p.source_project_id for p in g if p.source_project_id})}
            for g in groups.values()]


# ---------------------------------------------------------------------------------------------
def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.1f} %"


def _num(v: float | None, digits: int = 1) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


@router.get("/summary.md", response_class=PlainTextResponse)
def summary(request: Request, db: Session = Depends(get_session)) -> str:
    """One Markdown page with the numbers a report needs, per project."""
    o = overview(db)
    lines = [
        "# FlowMark report data",
        f"Generated {o['generated_at']} · commit {o['git']['commit']} ({o['git']['last_commit']})",
        "",
        "## Models",
        *[f"- {name}: {mb} MB" for name, mb in o["models"]["files"].items()],
        *[f"- {k}: {v.get('detail')}" for k, v in o["models"]["status"].items()],
        "",
        f"Backend tests defined: {o['backend_tests_defined']}. Totals: " + ", ".join(f"{k} {v}" for k, v in o["totals"].items()),
        "",
    ]
    for p in projects(db):
        d = project(p["id"], request, db)
        st, sc = d["effort_stats"], d["scorecard"]
        q = sc["model_quality"]
        lines += [
            f"## Project {p['id']}: {p['name']}",
            f"{p['images']} images ({p['done']} done), {p['annotations']} annotations by source {p['by_source']}. "
            f"Labels: {', '.join(p['labels']) or '–'}",
            "",
            "### Effort (manual vs AI-assisted)",
            "| Mode | Sessions | Objects | Median s/object | Median clicks/object |",
            "|---|---|---|---|---|",
        ]
        for m in ("manual", "ai"):
            pm = st["per_mode"][m]
            lines.append(f"| {m} | {pm['sessions']} | {pm['objects']} | {_num(pm['seconds_per_object']['median'])} | "
                         f"{_num(pm['clicks_per_object']['median'])} |")
        lines += [
            f"Speed-up (median): {_num(st['speed_up_median'], 2)}× · proposal accept rate {_pct(st['proposals']['accept_rate'])}",
            "",
            "### Model quality (AI vs final checked labels)",
            f"mAP@0.5 {_pct(q['map50'])} · mean IoU {_num(q['mean_iou'], 3)} ({q['iou_pairs']} boxes) · "
            f"{q['suggestions']} suggestions vs {q['truths']} final labels",
            *[f"- {name}: AP {_pct(v['ap50'])} ({v['truths']} labels, {v['suggestions']} suggestions)"
              for name, v in q["per_label"].items()],
            f"Scorecard total: kept {sc['total']['ai_kept']}, fixed {sc['total']['ai_fixed']}, removed {sc['total']['ai_removed']}, "
            f"drawn by user {sc['total']['hand']}; precision {_pct(sc['total']['precision'])}, recall {_pct(sc['total']['recall'])}",
            "",
            "### Figures (original | annotated)",
            f"All of this project: {str(request.base_url).rstrip('/')}/report/projects/{p['id']}/figures.zip",
            *[f"- {i['filename']}: {i['side_by_side']}" for i in d["images"] if sum(i["annotations"].values())][:12],
            "",
            "### Failure cases",
            *([f"- {f['filename']}: {f['wrong']} wrong, {f['missed']} missed, {f['right']} right "
               f"({_links(request, f['image_id'])['side_by_side']})" for f in sc["failure_cases"]] or ["- none"]),
            "",
            "### Model latency (server-side ms)",
            *[f"- {k}: median {_num(v.get('median'))} (n {v.get('n')})" for k, v in st.get("inference_ms", {}).items()],
            "",
            "### Learned rules",
            f"{d['learned_rules']}",
            "",
        ]
    pats = patterns(db)
    lines += ["## Saved patterns", *([f"- {p['name']}: {p['examples']} example(s)" for p in pats] or ["- none"])]
    return "\n".join(lines) + "\n"


@router.get("/images/{image_id}/side-by-side.jpg")
def image_side_by_side(image_id: int, db: Session = Depends(get_session)) -> Response:
    """Report figure: the original next to the same image with its FlowMark annotations."""
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(404, "image not found")
    return Response(side_by_side(db, image), media_type="image/jpeg",
                    headers={"Content-Disposition": f'inline; filename="{safe_name(image.filename)}_side_by_side.jpg"'})


@router.get("/projects/{project_id}/figures.zip")
def project_figures(project_id: int, limit: int = Query(default=12, ge=1, le=100),
                    db: Session = Depends(get_session)) -> Response:
    """Side-by-side figures of a project's annotated images, failure cases first."""
    p = _project_or_404(db, project_id)
    images = list(db.exec(select(Image).where(Image.project_id == project_id).order_by(Image.id)).all())  # type: ignore[arg-type]
    failures = [f["image_id"] for f in scorecard(project_id, False, db)["failure_cases"]]
    return Response(figures_zip(db, images, failures, limit), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{safe_name(p.name)}_figures.zip"'})


def install(app: FastAPI) -> None:
    """Mount the reporting interface on the app (called by backend/app/main.py)."""
    app.include_router(router)
