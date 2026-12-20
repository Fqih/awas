import cv2
import numpy as np

from awas.render import draw_tracks, to_jpeg
from awas.tracker import Track

CLASSES = {2: "Drone"}


def track(cls=2):
    return Track(1, cls, 0.9, (10.0, 10.0, 50.0, 40.0))


def test_draw_returns_a_copy_and_marks_the_box():
    frame = np.zeros((100, 100, 3), np.uint8)
    out = draw_tracks(frame, [track()], CLASSES)
    assert frame.sum() == 0
    assert out.sum() > 0


def test_draw_with_no_tracks_is_identical():
    frame = np.full((50, 50, 3), 7, np.uint8)
    assert (draw_tracks(frame, [], CLASSES) == frame).all()


def test_unknown_class_does_not_crash():
    draw_tracks(np.zeros((100, 100, 3), np.uint8), [track(cls=9)], CLASSES)


def test_to_jpeg_returns_jpeg_bytes():
    assert to_jpeg(np.zeros((100, 100, 3), np.uint8)).startswith(b"\xff\xd8")


def test_to_jpeg_downsizes_wide_frames():
    data = to_jpeg(np.zeros((960, 1280, 3), np.uint8), max_width=640)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 640
    assert img.shape[0] == 480
