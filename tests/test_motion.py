import numpy as np

from awas.motion import MotionMeter


def frame_with_square(x):
    f = np.zeros((480, 640, 3), dtype=np.uint8)
    f[100:160, x : x + 60] = 255
    return f


def test_first_frame_scores_zero():
    assert MotionMeter().score(frame_with_square(100)) == 0.0


def test_identical_frames_score_zero():
    m = MotionMeter()
    m.score(frame_with_square(100))
    assert m.score(frame_with_square(100)) == 0.0


def test_moved_object_scores_positive_and_is_clamped():
    m = MotionMeter()
    m.score(frame_with_square(100))
    s = m.score(frame_with_square(300))
    assert 0.0 < s <= 1.0


def test_small_change_scores_below_saturation():
    m = MotionMeter(saturation=0.5)
    m.score(frame_with_square(100))
    assert 0.0 < m.score(frame_with_square(110)) < 1.0


def test_none_and_empty_frames_score_zero():
    m = MotionMeter()
    assert m.score(None) == 0.0
    assert m.score(np.zeros((0, 0, 3), dtype=np.uint8)) == 0.0


def test_grayscale_frame_is_accepted():
    m = MotionMeter()
    m.score(np.zeros((120, 160), dtype=np.uint8))
    assert m.score(np.full((120, 160), 255, dtype=np.uint8)) == 1.0
