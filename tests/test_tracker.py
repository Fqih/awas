import numpy as np
import pytest

pytest.importorskip("ultralytics")

from awas.detector import Detections
from awas.tracker import CameraTracker, Track

FRAME = np.zeros((480, 640, 3), np.uint8)


def one_box(cls=2, conf=0.9, x=100.0):
    return Detections(
        np.array([[x, 100, 40, 30]], np.float32),
        np.array([conf], np.float32),
        np.array([cls], np.float32),
    )


def test_same_object_keeps_one_id_across_updates():
    t = CameraTracker()
    ids = {t.update(one_box(x=100 + i), FRAME)[0].track_id for i in range(4)}
    assert len(ids) == 1


def test_track_carries_class_conf_and_box():
    track = CameraTracker().update(one_box(cls=2, conf=0.9), FRAME)[0]
    assert isinstance(track, Track)
    assert track.cls == 2
    assert track.conf == pytest.approx(0.9, abs=1e-3)
    assert len(track.xyxy) == 4


def test_no_detections_returns_empty_tuple():
    assert CameraTracker().update(Detections.empty(), FRAME) == ()


def test_low_confidence_box_does_not_start_a_track():
    assert CameraTracker().update(one_box(conf=0.3), FRAME) == ()


def test_object_that_disappears_stops_being_reported():
    t = CameraTracker()
    for i in range(3):
        t.update(one_box(x=100 + i), FRAME)
    assert t.update(Detections.empty(), FRAME) == ()
