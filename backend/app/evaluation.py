"""Model quality from the app's own log: the AI's suggestions judged against the user's final labels.

No extra ground truth is needed: the labels the user kept, fixed or drew on an image are taken as
the truth for that image (user-verified labels). Two standard detection metrics follow:

- mAP@0.5: every suggestion the AI made (accepted or rejected, with its score and box) is a
  detection. Per label, detections are sorted by score and matched to the final labels of the same
  name at IoU >= 0.5 (each final label matched once). Average precision is the area under the
  precision-recall curve (all-point interpolation, as in PASCAL VOC 2010+ / COCO); mAP is the mean
  over labels that have final labels. Final labels the AI never suggested count as misses.
- Mean IoU: for accepted suggestions still on the image, the IoU between the AI's original box and
  the final box after the user's corrections (1.0 when it was kept unchanged).

Only suggestions logged with their box count (answers before the box was logged cannot be matched).
"""

from collections import defaultdict
from typing import Any

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def as_xyxy(geometry: dict[str, Any]) -> Box | None:
    """Box of a geometry: {x, y, w, h} or {points: [...]}. None when it has no area."""
    try:
        if "points" in geometry:
            xs, ys = geometry["points"][0::2], geometry["points"][1::2]
            box = (min(xs), min(ys), max(xs), max(ys))
        else:
            box = (geometry["x"], geometry["y"], geometry["x"] + geometry["w"], geometry["y"] + geometry["h"])
    except (KeyError, TypeError, ValueError):
        return None
    box = tuple(float(v) for v in box)  # type: ignore[assignment]
    return box if box[2] > box[0] and box[3] > box[1] else None  # type: ignore[return-value]


def iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def average_precision(hits: list[bool], n_truth: int) -> float:
    """All-point interpolated AP from score-sorted hit flags and the number of true objects."""
    if n_truth == 0:
        return 0.0
    tp = fp = 0
    recalls, precisions = [], []
    for hit in hits:
        tp, fp = tp + hit, fp + (not hit)
        recalls.append(tp / n_truth)
        precisions.append(tp / (tp + fp))
    ap, prev_r = 0.0, 0.0
    for i, r in enumerate(recalls):
        if r > prev_r:  # area of each recall step at the best precision from here on
            ap += (r - prev_r) * max(precisions[i:])
            prev_r = r
    return ap


def detection_map(detections: list[dict], truths: list[dict], iou_threshold: float = 0.5) -> dict:
    """mAP over labels. detections: {image_id, label, score, box}; truths: {image_id, label, box}."""
    truth_by: dict[tuple[str, int], list[Box]] = defaultdict(list)
    for t in truths:
        truth_by[(t["label"].lower(), t["image_id"])].append(t["box"])
    n_truth: dict[str, int] = defaultdict(int)
    for (label, _), boxes in truth_by.items():
        n_truth[label] += len(boxes)

    per_label: dict[str, dict] = {}
    by_label: dict[str, list[dict]] = defaultdict(list)
    for d in detections:
        by_label[d["label"].lower()].append(d)
    for label in sorted(set(n_truth) | set(by_label)):
        used: dict[int, set[int]] = defaultdict(set)
        hits = []
        for d in sorted(by_label.get(label, []), key=lambda d: -d["score"]):
            boxes = truth_by.get((label, d["image_id"]), [])
            best, best_iou = -1, iou_threshold
            for k, b in enumerate(boxes):
                v = iou(d["box"], b)
                if k not in used[d["image_id"]] and v >= best_iou:
                    best, best_iou = k, v
            if best >= 0:
                used[d["image_id"]].add(best)
            hits.append(best >= 0)
        per_label[label] = {"ap50": average_precision(hits, n_truth[label]) if n_truth[label] else None,
                            "suggestions": len(hits), "truths": n_truth[label]}
    aps = [v["ap50"] for v in per_label.values() if v["ap50"] is not None]
    return {"map50": sum(aps) / len(aps) if aps else None, "per_label": per_label,
            "suggestions": len(detections), "truths": len(truths)}
