"""Saved patterns: mark an object once, it is suggested in other projects (no training)."""
from app.routes.patterns import SCORE_FLOOR, shown_score

from .test_api import _setup
from .test_similar import _FakeOwl, _FakeYoloCat


def test_saved_pattern_is_suggested_in_another_project(client, monkeypatch):
    from app.inference import registry

    monkeypatch.setattr(registry, "get_yolo", lambda: _FakeYoloCat())
    monkeypatch.setattr(registry, "get_owl", lambda: _FakeOwl())
    pid, _, image = _setup(client)
    xbox = client.post(f"/api/projects/{pid}/labels", json={"name": "xbox", "color": "#00ff00"}).json()
    created = client.post("/api/patterns", json={
        "image_id": image["id"], "label_id": xbox["id"], "box": {"x": 2, "y": 2, "w": 20, "h": 20}})
    assert created.status_code == 201, created.text
    pattern = created.json()
    try:
        assert pattern["name"] == "xbox" and pattern["source_project_id"] == pid
        assert [p["id"] for p in client.get("/api/patterns").json()] == [pattern["id"]]

        # A new project that has no "xbox" label and whose detector has no xbox class.
        _, _, other = _setup(client)
        dets = client.post(f"/api/images/{other['id']}/detect", json={}).json()["detections"]
        found = [d for d in dets if d["label"] == "xbox"]
        assert found and all(d["model"] == "pattern" and d["class_id"] == -1 for d in found)
        assert all(SCORE_FLOOR <= d["score"] <= 1.0 for d in found)
        assert [d["label"] for d in dets if d["model"] != "pattern"] == ["cat"]  # detector still runs

        off = client.post(f"/api/images/{other['id']}/detect", json={"patterns": False}).json()["detections"]
        assert all(d["model"] != "pattern" for d in off)
    finally:
        assert client.delete(f"/api/patterns/{pattern['id']}").status_code == 204
    assert client.get("/api/patterns").json() == []
    assert client.delete(f"/api/patterns/{pattern['id']}").status_code == 404


def test_pattern_label_must_belong_to_the_image_project(client):
    pid, _, image = _setup(client)
    other_pid, other_label, _ = _setup(client)
    res = client.post("/api/patterns", json={"image_id": image["id"], "label_id": other_label,
                                             "box": {"x": 2, "y": 2, "w": 20, "h": 20}})
    assert res.status_code == 404


def test_shown_score_maps_cutoff_and_example_to_detector_scale():
    assert shown_score(0.2, 0.2, 0.6) == SCORE_FLOOR
    assert shown_score(0.6, 0.2, 0.6) == 1.0
    assert shown_score(0.1, 0.2, 0.6) == SCORE_FLOOR  # below the cut-off never happens, but stays bounded


def test_nested_matches_of_one_name_count_as_one_object():
    import numpy as np
    from app.routes.patterns import _same_object
    controller = np.array([100, 100, 300, 220], dtype=np.float32)
    button = np.array([250, 120, 280, 150], dtype=np.float32)      # inside the controller
    half = np.array([100, 100, 210, 220], dtype=np.float32)        # left half of it
    other = np.array([400, 100, 600, 220], dtype=np.float32)       # a second controller
    assert _same_object(controller, button) and _same_object(controller, half)
    assert not _same_object(controller, other)
