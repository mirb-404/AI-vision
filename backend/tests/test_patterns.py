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


def test_pattern_follows_edits_of_its_mark(client, monkeypatch):
    from app.inference import registry

    monkeypatch.setattr(registry, "get_owl", lambda: _FakeOwl())
    pid, cat_id, image = _setup(client)
    iid = image["id"]
    xbox = client.post(f"/api/projects/{pid}/labels", json={"name": "xbox", "color": "#00ff00"}).json()
    mark = {"id": "m1", "label_id": xbox["id"], "kind": "box", "geometry": {"x": 2, "y": 2, "w": 20, "h": 20}}
    client.put(f"/api/images/{iid}/annotations", json={"annotations": [mark]})
    body = {"image_id": iid, "label_id": xbox["id"], "annotation_id": "m1", "box": mark["geometry"]}
    first = client.post("/api/patterns", json=body).json()
    try:
        # Saving the same mark again updates its pattern: still one.
        again = client.post("/api/patterns", json=body).json()
        assert again["id"] == first["id"] and len(client.get("/api/patterns").json()) == 1

        # Renamed mark: the pattern takes the new name on the next autosave.
        client.put(f"/api/images/{iid}/annotations", json={"annotations": [{**mark, "label_id": cat_id}]})
        assert [p["name"] for p in client.get("/api/patterns").json()] == ["cat"]

        # Moved mark: learned again from the new box (stored box follows).
        from app.db import engine
        from sqlmodel import Session
        from app.tables import Pattern
        moved = {**mark, "label_id": cat_id, "geometry": {"x": 40, "y": 5, "w": 20, "h": 25}}
        client.put(f"/api/images/{iid}/annotations", json={"annotations": [moved]})
        with Session(engine) as db:
            assert db.get(Pattern, first["id"]).box == [40.0, 5.0, 60.0, 30.0]

        # Deleted mark: the pattern stays (the user's teaching).
        client.put(f"/api/images/{iid}/annotations", json={"annotations": []})
        assert len(client.get("/api/patterns").json()) == 1
    finally:
        client.delete(f"/api/patterns/{first['id']}")


def test_old_database_gets_new_pattern_columns(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from app import db as db_mod

    old = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with old.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE pattern (id INTEGER PRIMARY KEY, name VARCHAR, embedding JSON, "
                             "threshold FLOAT, top FLOAT, source_project_id INTEGER, source_image_id INTEGER, "
                             "created_at DATETIME)")
    monkeypatch.setattr(db_mod, "engine", old)
    db_mod._add_missing_columns()
    with old.begin() as conn:
        cols = {r[1] for r in conn.exec_driver_sql("PRAGMA table_info(pattern)")}
    assert {"annotation_id", "box"} <= cols
    db_mod._add_missing_columns()  # running again changes nothing


def test_strict_cut_is_stricter_than_the_saved_one():
    from app.routes.patterns import SAVE_FRAC, strict_cut
    bg, top = 0.1, 0.9
    saved = bg + SAVE_FRAC * (top - bg)
    assert abs(strict_cut(saved, top) - (bg + 0.7 * (top - bg))) < 1e-6 and strict_cut(saved, top) > saved
