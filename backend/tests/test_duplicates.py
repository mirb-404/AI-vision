"""'Once an area is marked, the AI does not mark it again' (routes/ai.py is_duplicate)."""
import numpy as np

from app.routes.ai import is_duplicate

B = lambda *v: np.array(v, dtype=np.float32)  # noqa: E731
NONE = np.zeros((0, 4), dtype=np.float32)


def test_same_object_other_label_is_duplicate():
    building = B(100, 100, 300, 500)
    # "boat" box over almost the same area as a marked "skyscraper"
    assert is_duplicate(B(105, 110, 300, 490), np.stack([building]), NONE)


def test_patch_inside_marked_same_label_is_duplicate():
    building = B(100, 100, 300, 500)
    window_patch = B(150, 200, 220, 260)  # a piece of the same building, same label
    assert is_duplicate(window_patch, np.stack([building]), np.stack([building]))


def test_big_box_over_marked_same_label_is_duplicate():
    building = B(100, 100, 300, 500)
    assert is_duplicate(B(50, 50, 400, 600), np.stack([building]), np.stack([building]))


def test_other_label_in_front_of_marked_object_is_kept():
    building = B(100, 100, 300, 500)
    boat = B(150, 420, 260, 480)  # inside the building's box, but a different label
    assert not is_duplicate(boat, np.stack([building]), NONE)


def test_separate_object_is_kept():
    building = B(100, 100, 300, 500)
    other = B(400, 100, 600, 500)
    assert not is_duplicate(other, np.stack([building]), np.stack([building]))
