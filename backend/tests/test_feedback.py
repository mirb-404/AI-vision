"""Learning from Yes / No / Rename answers per project (routes/feedback.py)."""
from app.routes.feedback import best_cutoff

from .test_api import _setup


def _answer(client, pid, sid, kind, label, score, **extra):
    res = client.post(f"/api/projects/{pid}/events", json={"events": [
        {"session_id": sid, "kind": kind, "payload": {"label": label, "score": score, **extra}}]})
    assert res.status_code == 204, res.text


def test_best_cutoff_separates_yes_from_no():
    assert 0.4 < best_cutoff([0.8, 0.9, 0.7], [0.3, 0.4]) <= 0.7  # between the highest No and lowest Yes
    assert best_cutoff([0.5], [0.6, 0.65]) > 0.65  # 2 No above 1 Yes: hiding all is most right


def test_project_learns_bars_trust_and_renames(client):
    pid, _, _ = _setup(client)
    sid = client.post(f"/api/projects/{pid}/sessions", json={"mode": "ai", "participant": ""}).json()["id"]
    # "boat": the user says No to low scores, Yes to high ones.
    for s in (0.35, 0.4, 0.45):
        _answer(client, pid, sid, "proposal_rejected", "boat", s)
    for s in (0.8, 0.85):
        _answer(client, pid, sid, "proposal_accepted", "boat", s)
    # "person": always Yes -> trusted.
    for s in (0.55, 0.6, 0.7, 0.8, 0.9):
        _answer(client, pid, sid, "proposal_accepted", "person", s)
    # auto-added boxes are not answers.
    _answer(client, pid, sid, "proposal_rejected", "person", 0.9, auto=True)
    # "Remote" renamed to "game controller" twice.
    for s in (0.5, 0.6):
        _answer(client, pid, sid, "proposal_accepted", "game controller", s, renamed_from="Remote")

    fb = client.get(f"/api/projects/{pid}/feedback").json()
    assert 0.45 < fb["labels"]["boat"]["min_score"] <= 0.8 and not fb["labels"]["boat"]["trusted"]
    assert fb["labels"]["person"]["trusted"] and fb["labels"]["person"]["trust_score"] == 0.55
    assert fb["renames"] == {"remote": "game controller"}
    assert "game controller" not in fb["labels"]  # a rename is a name fix, not a score answer

    # Other projects learn nothing from it.
    other, _, _ = _setup(client)
    assert client.get(f"/api/projects/{other}/feedback").json()["answers"] == 0

    # Reset: rules are gone, later answers count again.
    assert client.post(f"/api/projects/{pid}/feedback/reset").json()["labels"] == {}
    assert client.get(f"/api/projects/{pid}/feedback").json() == {"labels": {}, "renames": {}, "answers": 0}
    _answer(client, pid, sid, "proposal_accepted", "boat", 0.9)
    assert client.get(f"/api/projects/{pid}/feedback").json()["answers"] == 1


def test_one_misclick_changes_nothing(client):
    pid, _, _ = _setup(client)
    sid = client.post(f"/api/projects/{pid}/sessions", json={"mode": "ai", "participant": ""}).json()["id"]
    _answer(client, pid, sid, "proposal_rejected", "dog", 0.9)
    _answer(client, pid, sid, "proposal_accepted", "Remote", 0.5, renamed_from="dog")
    fb = client.get(f"/api/projects/{pid}/feedback").json()
    assert fb["labels"]["dog"]["min_score"] is None and fb["renames"] == {}


def test_only_no_answers_hide_everything_up_to_the_highest_no():
    assert best_cutoff([], [0.4, 0.5, 0.45]) > 0.5


def test_rejected_spots_are_remembered_per_image(client):
    pid, _, image = _setup(client)
    iid = image["id"]
    sid = client.post(f"/api/projects/{pid}/sessions", json={"mode": "ai", "participant": ""}).json()["id"]
    box = {"x": 10, "y": 20, "w": 30, "h": 40}
    res = client.post(f"/api/projects/{pid}/events", json={"events": [
        {"session_id": sid, "image_id": iid, "kind": "proposal_rejected", "payload": {"label": "controller", "score": 0.5, "box": box}},
        {"session_id": sid, "image_id": iid, "kind": "proposal_rejected", "payload": {"label": "old", "score": 0.5}},  # no box
        {"session_id": sid, "image_id": iid + 999, "kind": "proposal_rejected", "payload": {"label": "x", "score": 0.5, "box": box}},
    ]})
    assert res.status_code == 204
    assert client.get(f"/api/images/{iid}/rejections").json() == [{"label": "controller", "box": {k: float(v) for k, v in box.items()}}]
    client.post(f"/api/projects/{pid}/feedback/reset")
    assert client.get(f"/api/images/{iid}/rejections").json() == []
