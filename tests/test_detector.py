import numpy as np
import pytest

from awas.detector import Detections, measure_budget_hz


def make(n):
    return Detections(
        xywh=np.array([[10, 10, 4, 6]] * n, dtype=np.float32),
        conf=np.linspace(0.1, 0.9, n, dtype=np.float32),
        cls=np.arange(n, dtype=np.float32),
    )


def test_empty_has_zero_length_and_right_shapes():
    d = Detections.empty()
    assert len(d) == 0
    assert d.xywh.shape == (0, 4)
    assert d.xyxy.shape == (0, 4)


def test_boolean_mask_indexing_returns_detections():
    d = make(3)
    sub = d[d.conf > 0.4]
    assert isinstance(sub, Detections)
    assert len(sub) == 2


def test_xyxy_converts_center_format():
    d = Detections(
        np.array([[10, 20, 4, 6]], dtype=np.float32),
        np.array([0.9], dtype=np.float32),
        np.array([2], dtype=np.float32),
    )
    assert d.xyxy.tolist() == [[8.0, 17.0, 12.0, 23.0]]


class ClockedDetector:
    def __init__(self, state, step):
        self.state, self.step, self.calls = state, step, 0

    def detect(self, frame):
        self.calls += 1
        self.state[0] += self.step
        return Detections.empty()


def test_budget_uses_headroom_over_measured_latency():
    state = [0.0]
    det = ClockedDetector(state, 0.05)
    hz = measure_budget_hz(det, np.zeros((4, 4, 3), np.uint8), runs=10, clock=lambda: state[0])
    assert hz == pytest.approx(0.8 / 0.05)
    assert det.calls == 11  # one warm-up + ten timed runs


def test_budget_never_divides_by_zero():
    state = [0.0]
    det = ClockedDetector(state, 0.0)
    hz = measure_budget_hz(det, np.zeros((4, 4, 3), np.uint8), runs=3, clock=lambda: state[0])
    assert hz > 0
