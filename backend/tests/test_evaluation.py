"""Model quality from the app's log (app/evaluation.py) and its place in the scorecard."""
from app.evaluation import as_xyxy, average_precision, detection_map, iou

from .test_api import _setup


def test_iou_and_boxes():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9
    assert as_xyxy({"x": 1, "y": 2, "w": 3, "h": 4}) == (1.0, 2.0, 4.0, 6.0)
    assert as_xyxy({"points": [0, 0, 4, 0, 4, 2]}) == (0.0, 0.0, 4.0, 2.0)
    assert as_xyxy({"x": 1, "y": 1, "w": 0, "h": 3}) is None


def test_average_precision_textbook_cases():
    assert average_precision([True, True], 2) == 1.0
    assert average_precision([False, True], 1) == 0.5        # the hit comes at precision 1/2
    assert average_precision([True], 2) == 0.5               # half the objects never found


def test_detection_map_matches_each_truth_once_by_label():
    truths = [{"image_id": 1, "label": "cat", "box": (0, 0, 10, 10)},
              {"image_id": 1, "label": "dog", "box": (20, 20, 30, 30)}]
    dets = [{"image_id": 1, "label": "Cat", "score": 0.9, "box": (0, 0, 10, 11)},   # hit
            {"image_id": 1, "label": "cat", "score": 0.8, "box": (0, 0, 10, 10)},   # duplicate: miss
            {"image_id": 1, "label": "dog", "score": 0.7, "box": (50, 50, 60, 60)}]  # wrong place: miss
    out = detection_map(dets, truths)
    assert out["per_label"]["cat"]["ap50"] == 1.0 and out["per_label"]["dog"]["ap50"] == 0.0
    assert out["map50"] == 0.5


def test_scorecard_reports_model_quality_and_failure_cases(client):
    pid, cat_id, image = _setup(client)
    iid = image["id"]
    sid = client.post(f"/api/projects/{pid}/sessions", json={"mode": "ai", "participant": ""}).json()["id"]
    # Final labels: the AI's cat (fixed by the user: box moved a little) and a hand-drawn cat.
    client.put(f"/api/images/{iid}/annotations", json={"annotations": [
        {"id": "eval-a1", "label_id": cat_id, "kind": "box", "geometry": {"x": 0, "y": 0, "w": 10, "h": 10}, "source": "ai_edited"},
        {"id": "eval-h1", "label_id": cat_id, "kind": "box", "geometry": {"x": 30, "y": 10, "w": 10, "h": 10}, "source": "manual"},
    ]})
    client.post(f"/api/projects/{pid}/events", json={"events": [
        {"session_id": sid, "image_id": iid, "annotation_id": "eval-a1", "kind": "proposal_accepted",
         "payload": {"label": "cat", "score": 0.9, "box": {"x": 0, "y": 0, "w": 10, "h": 12}}},
        {"session_id": sid, "image_id": iid, "kind": "proposal_rejected",
         "payload": {"label": "cat", "score": 0.5, "box": {"x": 50, "y": 30, "w": 8, "h": 8}}},
    ]})
    card = client.get(f"/api/projects/{pid}/scorecard").json()
    q = card["model_quality"]
    assert q["suggestions"] == 2 and q["truths"] == 2
    assert q["map50"] == 0.5                       # found 1 of 2 cats, first at full precision
    assert abs(q["mean_iou"] - 100 / 120) < 1e-9 and q["iou_pairs"] == 1
    fail = card["failure_cases"]
    assert fail and fail[0]["image_id"] == iid and fail[0]["missed"] == 1
