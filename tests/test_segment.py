"""Tests for splitting ink into digits. They need no trained model."""

import cv2
import numpy as np

from src.data.segment import Candidate, best_path, find_layout, list_candidates
from src.data.synthetic import CLEAR_GAPS, compose_number


def blocks(*boxes, shape=(120, 400)):
    """Ink made of filled rectangles, given as (left, top, right, bottom)."""
    ink = np.zeros(shape, np.uint8)
    for left, top, right, bottom in boxes:
        ink[top:bottom, left:right] = 255
    return ink


def layout_of(ink):
    return find_layout(ink, ink)


def test_shapes_are_read_from_left_to_right():
    layout = layout_of(blocks((200, 20, 215, 100), (20, 25, 35, 105), (110, 15, 125, 95)))
    assert len(layout.rows) == 1
    lefts = [layout.boxes[piece][0] for piece in layout.rows[0]]
    assert lefts == [20, 110, 200]


def test_rows_are_found_from_top_to_bottom():
    ink = blocks((20, 160, 35, 230), (20, 20, 35, 90), (80, 25, 95, 95), shape=(260, 200))
    assert [len(row) for row in layout_of(ink).rows] == [2, 1]


def test_sloping_writing_stays_in_one_row():
    boxes = [(20 + 60 * i, 20 + 25 * i, 35 + 60 * i, 90 + 25 * i) for i in range(6)]
    assert len(layout_of(blocks(*boxes, shape=(260, 400))).rows) == 1


def test_a_small_stroke_joins_the_row_of_the_digit_beside_it():
    layout = layout_of(blocks((20, 40, 40, 100), (45, 25, 75, 33)))
    assert [len(row) for row in layout.rows] == [2]


def test_touching_shapes_are_cut_apart():
    ink = np.zeros((120, 200), np.uint8)
    cv2.circle(ink, (60, 60), 38, 255, 8)
    cv2.circle(ink, (134, 60), 38, 255, 8)  # The two rings share one edge.
    layout = layout_of(ink)
    assert cv2.connectedComponents(ink)[0] == 2  # Background and one shape.
    assert len(layout.rows[0]) >= 2
    assert any(70 < c.box[2] < 115 and c.box[0] < 30 for c in list_candidates(layout))


def test_cutting_loses_no_ink():
    ink = np.zeros((120, 200), np.uint8)
    cv2.circle(ink, (60, 60), 38, 255, 8)
    np.testing.assert_array_equal(layout_of(ink).pieces > 0, ink > 0)


def test_best_path_uses_every_piece_once():
    def make(start, stop):
        return Candidate(0, start, stop, (0, 0, 1, 1))

    candidates = [make(0, 1), make(0, 2), make(1, 2), make(1, 3), make(2, 3)]
    joined_first = np.log([0.1, 0.9, 0.1, 0.1, 0.8])
    assert best_path(candidates, joined_first, 3) == [1, 4]
    joined_last = np.log([0.9, 0.1, 0.1, 0.9, 0.1])
    assert best_path(candidates, joined_last, 3) == [0, 3]


def test_synthetic_numbers_know_which_digit_owns_each_pixel():
    images = np.stack([blocks((10, 4, 18, 24), shape=(28, 28))] * 10)
    number = compose_number(images, np.arange(10), 4, CLEAR_GAPS, np.random.default_rng(0))
    assert len(number.text) == 4
    assert set(np.unique(number.owner)) == {0, 1, 2, 3, 4}
    assert not number.ink[number.owner == 0].any()
