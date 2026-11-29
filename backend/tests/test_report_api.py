"""The read-only reporting interface (repo-root report_api/) mounted at /report."""
from .test_api import _setup


def test_report_api_serves_overview_projects_and_summary(client, monkeypatch):
    pid, label_id, image = _setup(client)
    sid = client.post(f"/api/projects/{pid}/sessions", json={"mode": "ai", "participant": "Alice"}).json()["id"]
    client.post(f"/api/projects/{pid}/events", json={"events": [
        {"session_id": sid, "image_id": image["id"], "kind": "image_opened", "payload": {}}]})

    index = client.get("/report/")
    assert index.status_code == 200 and "endpoints" in index.json()
    ov = client.get("/report/overview").json()
    assert ov["totals"]["projects"] >= 1 and ov["backend_tests_defined"] > 0
    assert any(p["id"] == pid for p in client.get("/report/projects").json())

    detail = client.get(f"/report/projects/{pid}").json()
    assert {"labels", "images", "effort_stats", "scorecard", "learned_rules"} <= set(detail)
    assert detail["images"][0]["file"].endswith(f"/api/images/{image['id']}/file")
    assert isinstance(client.get(f"/report/projects/{pid}/annotations").json(), list)

    ev = client.get(f"/report/projects/{pid}/events").json()
    assert ev["events"] and all(e["participant"] != "Alice" for e in ev["events"])  # anonymised
    assert ev["events"][0]["participant"].startswith("P")

    md = client.get("/report/summary.md")
    assert md.status_code == 200 and md.text.startswith("# FlowMark report data") and "Model quality" in md.text
    assert client.get("/report/projects/99999").status_code == 404


def test_report_api_token(client, monkeypatch):
    monkeypatch.setenv("REPORT_API_TOKEN", "s3cret")
    assert client.get("/report/overview").status_code == 401
    assert client.get("/report/overview?token=wrong").status_code == 401
    assert client.get("/report/overview?token=s3cret").status_code == 200
    assert client.get("/report/overview", headers={"X-Report-Token": "s3cret"}).status_code == 200


def test_report_figures_side_by_side_and_zip(client):
    import io
    import zipfile

    from PIL import Image as PILImage

    pid, label_id, image = _setup(client)
    iid = image["id"]
    client.put(f"/api/images/{iid}/annotations", json={"annotations": [
        {"id": "fig-a1", "label_id": label_id, "kind": "box", "geometry": {"x": 5, "y": 5, "w": 20, "h": 20}, "source": "ai"}]})
    res = client.get(f"/report/images/{iid}/side-by-side.jpg")
    assert res.status_code == 200 and res.headers["content-type"] == "image/jpeg"
    fig = PILImage.open(io.BytesIO(res.content))
    assert fig.width == 2 * round(720 * 64 / 48) + 3 * 16  # two 720 px-high panels side by side + gaps
    assert client.get("/report/images/999999/side-by-side.jpg").status_code == 404

    z = client.get(f"/report/projects/{pid}/figures.zip")
    assert z.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert len(names) == 1 and names[0].endswith("_side_by_side.jpg")
    detail = client.get(f"/report/projects/{pid}").json()
    assert detail["images"][0]["side_by_side"].endswith(f"/report/images/{iid}/side-by-side.jpg")
    assert "figures.zip" in client.get("/report/summary.md").text
