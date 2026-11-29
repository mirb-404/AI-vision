"""Pure numpy/OpenCV post-processing, independent of any model file."""

import cv2
import numpy as np


def mask_to_polygon(mask: np.ndarray, tolerance: float = 0.0015) -> list[float]:
    """Largest outer contour of a binary mask as a flat [x0, y0, x1, y1, ...] list.

    `tolerance` is the Douglas-Peucker epsilon as a fraction of the contour
    perimeter; it trades vertex count against boundary accuracy.
    Returns [] when the mask has no region with at least 3 vertices.
    """
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    epsilon = max(0.5, tolerance * cv2.arcLength(contour, True))
    approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(approx) < 3:
        return []
    return [float(v) for v in approx.flatten()]


OWNER_SHARE = 0.8  # an outline covering this much of the new mask is the same object (or its parent)
MIN_LEFT = 0.2     # carving that leaves less than this of the mask is undone
ONE_PIECE = 0.9    # the largest piece must hold this much of a carved mask, else the cut is undone


def _largest_share(mask: np.ndarray) -> float:
    """Share of the mask's pixels in its largest connected piece (1.0 = one piece)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 1.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return float(areas.max() / areas.sum())


def carve(mask: np.ndarray, exclude: list[list[float]]) -> np.ndarray:
    """Remove from `mask` the pixels already owned by other outlines: one pixel, one object.

    A rider on a horse: SAM given the horse's box also traces the rider; with the rider's outline in
    `exclude` the horse comes back without the rider. An outline covering >= OWNER_SHARE of the new
    mask is not carved (the new mask lies inside it: a part, or the same object, which the duplicate
    rule handles). If carving would leave < MIN_LEFT of the mask, the mask is returned unchanged.
    An outline holds one piece (mask_to_polygon keeps the largest), so a cut that splits the object
    (a person in front of a car, car visible on both sides) would drop a part: then the cut is
    undone too, and the overlap is kept rather than losing part of the object.
    Works inside the mask's bounding box, so large images and many outlines stay cheap.
    """
    ys, xs = np.nonzero(mask)
    if not len(ys) or not exclude:
        return mask
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[y0:y1, x0:x1].astype(bool)
    area = int(crop.sum())
    out = crop.copy()
    for poly in exclude:
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 3 or pts[:, 0].max() < x0 or pts[:, 0].min() >= x1 or pts[:, 1].max() < y0 or pts[:, 1].min() >= y1:
            continue
        shape = np.zeros(crop.shape, dtype=np.uint8)
        cv2.fillPoly(shape, [np.round(pts - [x0, y0]).astype(np.int32)], 1)
        owned = shape.astype(bool)
        overlap = int((crop & owned).sum())
        if overlap == 0 or overlap >= OWNER_SHARE * area:
            continue
        out &= ~owned
    if out.sum() < MIN_LEFT * area:
        return mask
    if _largest_share(out) < min(ONE_PIECE, _largest_share(crop)):
        return mask
    result = np.zeros(mask.shape, dtype=bool)
    result[y0:y1, x0:x1] = out
    return result


def merge_into(mask: np.ndarray, shapes: list[list[float]]) -> np.ndarray:
    """Add existing outlines to a mask and make the result one piece ("extend a mark").

    The user taps the part a mark missed; SAM traces that part, and the mark's own outline is
    added here. Pieces that do not touch are joined: first by closing small gaps, and if that is
    not enough by the convex hull of all pieces, because an outline holds a single piece and the
    user's intent is one object.
    """
    out = mask.astype(bool).copy()
    for poly in shapes:
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        if len(pts) >= 3:
            layer = np.zeros(out.shape, dtype=np.uint8)
            cv2.fillPoly(layer, [np.round(pts).astype(np.int32)], 1)
            out |= layer.astype(bool)
    binary = out.astype(np.uint8)
    if cv2.connectedComponents(binary, connectivity=8)[0] > 2:  # background + more than one piece
        k = max(3, int(0.01 * max(out.shape)) | 1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        if cv2.connectedComponents(binary, connectivity=8)[0] > 2:
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.convexHull(np.concatenate(contours))
            cv2.fillPoly(binary, [hull], 1)
    return binary.astype(bool)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression on xyxy boxes. Returns kept indices."""
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes.T
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def decode_yolo(output: np.ndarray, conf: float, iou: float, mask_dims: int = 0) -> np.ndarray:
    """Decode an Ultralytics ONNX detection output into rows [x1, y1, x2, y2, score, class].

    Handles both layouts:
    * end-to-end (YOLO26 / YOLOv10 style): (1, N, 6) already NMS-free, xyxy.
    * classic (YOLOv8 / YOLO11): (1, 4 + C, A) with cx, cy, w, h + class scores; NMS applied here.
    Coordinates stay in model-input pixels.
    mask_dims: trailing mask coefficients per box in segmentation exports (32 for -seg models,
    e.g. YOLOE prompt-free); only the boxes are used, so they are dropped.
    """
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[-1] == 6 + mask_dims and arr.shape[0] != 6 + mask_dims:
        rows = arr[arr[:, 4] >= conf][:, :6]
        return rows.astype(np.float32)

    if arr.shape[0] < arr.shape[1]:
        arr = arr.T  # -> (A, 4 + C)
    cls_scores = arr[:, 4:arr.shape[1] - mask_dims]
    cls = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(arr)), cls]
    mask = scores >= conf
    if not mask.any():
        return np.zeros((0, 6), dtype=np.float32)
    cx, cy, w, h = arr[mask, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    scores, cls = scores[mask], cls[mask]
    # Class-aware NMS: shift boxes of different classes apart so they never overlap.
    offset = cls[:, None].astype(np.float32) * (boxes.max() + 1.0)
    keep = nms(boxes + offset, scores, iou)
    return np.concatenate([boxes[keep], scores[keep, None], cls[keep, None].astype(np.float32)], axis=1)
