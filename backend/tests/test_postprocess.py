import numpy as np

from app.inference.postprocess import decode_yolo, mask_to_polygon, nms


def test_mask_to_polygon_rectangle():
    mask = np.zeros((50, 80), dtype=bool)
    mask[10:30, 20:60] = True
    poly = mask_to_polygon(mask)
    xs, ys = poly[0::2], poly[1::2]
    assert len(xs) == 4
    assert (min(xs), max(xs), min(ys), max(ys)) == (20, 59, 10, 29)


def test_mask_to_polygon_empty_and_largest():
    assert mask_to_polygon(np.zeros((10, 10), dtype=bool)) == []
    mask = np.zeros((40, 40), dtype=bool)
    mask[1:4, 1:4] = True  # small blob
    mask[10:35, 10:35] = True  # large blob wins
    xs = mask_to_polygon(mask)[0::2]
    assert min(xs) == 10


def test_nms_suppresses_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    assert nms(boxes, scores, 0.5) == [0, 2]


def test_decode_yolo_classic_layout():
    # (1, 4 + 2 classes, 10 anchors): cx, cy, w, h, score_c0, score_c1.
    # Real exports have far more anchors than channels (84 x 8400); layout detection relies on that.
    out = np.zeros((1, 6, 10), dtype=np.float32)
    out[0, :, 0] = [50, 50, 20, 20, 0.9, 0.1]
    out[0, :, 1] = [51, 51, 20, 20, 0.8, 0.0]  # overlaps anchor 0, same class -> suppressed
    out[0, :, 2] = [51, 51, 20, 20, 0.0, 0.7]  # same place, other class -> kept
    rows = decode_yolo(out, conf=0.25, iou=0.45)
    assert rows.shape == (2, 6)
    assert rows[0].tolist() == [40, 40, 60, 60, np.float32(0.9), 0]
    assert rows[1][5] == 1


def test_decode_yolo_end_to_end_layout():
    out = np.zeros((1, 300, 6), dtype=np.float32)
    out[0, 0] = [1, 2, 3, 4, 0.8, 5]
    out[0, 1] = [1, 2, 3, 4, 0.05, 5]
    rows = decode_yolo(out, conf=0.25, iou=0.45)
    assert rows.shape == (1, 6) and rows[0][5] == 5


def test_decode_yolo_segmentation_export_drops_mask_coefficients():
    # YOLOE prompt-free is a -seg export: (1, 4 + C + 32, anchors). Mask coefficients must not be
    # read as class scores (a large coefficient would otherwise become a fake class).
    out = np.zeros((1, 4 + 2 + 32, 40), dtype=np.float32)
    out[0, :6, 0] = [50, 50, 20, 20, 0.0, 0.8]
    out[0, 6:, :] = 5.0  # big mask coefficients everywhere
    rows = decode_yolo(out, conf=0.25, iou=0.45, mask_dims=32)
    assert rows.shape == (1, 6)
    assert rows[0][5] == 1 and abs(rows[0][4] - 0.8) < 1e-6


def test_decode_yolo_end_to_end_segmentation_export():
    out = np.zeros((1, 300, 6 + 32), dtype=np.float32)
    out[0, 0, :6] = [10, 10, 30, 30, 0.9, 3]
    rows = decode_yolo(out, conf=0.25, iou=0.45, mask_dims=32)
    assert rows.shape == (1, 6) and rows[0].tolist()[5] == 3


def test_carve_removes_pixels_owned_by_another_outline():
    from app.inference.postprocess import carve
    # Horse mask 0..100 x 40..100; the rider's outline covers the top-middle 40..60 x 20..60.
    mask = np.zeros((120, 120), bool)
    mask[40:100, 0:100] = True
    mask[20:40, 40:60] = True  # SAM also traced the rider's upper body
    rider = [40, 20, 60, 20, 60, 60, 40, 60]
    out = carve(mask, [rider])
    assert not out[30, 50] and not out[50, 50]   # rider pixels gone
    assert out[80, 10] and out[50, 90]           # horse kept


def test_carve_keeps_mask_inside_a_bigger_outline():
    from app.inference.postprocess import carve
    # Tracing the rider while the (bad) horse outline already covers the rider: the rider stays.
    mask = np.zeros((120, 120), bool)
    mask[20:60, 40:60] = True
    horse_with_rider = [0, 0, 110, 0, 110, 110, 0, 110]
    assert carve(mask, [horse_with_rider]).sum() == mask.sum()


def test_carve_is_undone_when_it_would_split_the_object():
    from app.inference.postprocess import carve
    # Car 0..100 wide; a person stands in the middle, top to bottom: cutting would leave two halves,
    # and an outline keeps one piece, so half the car would be lost. The cut is undone.
    mask = np.zeros((60, 100), bool)
    mask[10:50, 0:100] = True
    person = [40, 0, 60, 0, 60, 59, 40, 59]
    assert carve(mask, [person]).sum() == mask.sum()


def test_merge_into_extends_a_mark_as_one_piece():
    from app.inference.postprocess import merge_into
    # The mark covers the left 70 % of a building; SAM traced the missing right part.
    missing = np.zeros((100, 100), bool)
    missing[20:80, 70:95] = True
    mark = [10, 20, 70, 20, 70, 80, 10, 80]
    out = merge_into(missing, [mark])
    assert out[50, 15] and out[50, 90] and out[50, 70]
    n, _ = __import__("cv2").connectedComponents(out.astype(np.uint8))
    assert n == 2  # background + one piece


def test_merge_into_bridges_pieces_that_do_not_touch():
    from app.inference.postprocess import merge_into
    far = np.zeros((100, 100), bool)
    far[40:60, 80:95] = True
    out = merge_into(far, [[5, 40, 30, 40, 30, 60, 5, 60]])
    n, _ = __import__("cv2").connectedComponents(out.astype(np.uint8))
    assert n == 2 and out[50, 55]  # joined through the gap
