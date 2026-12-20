"""Fakes for engine and simulation tests. Camera value v has frame pixels == v."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from awas.capture import Grab
from awas.config import parse_config
from awas.core import Engine
from awas.detector import Detections
from awas.store import EventStore
from awas.tracker import Track


class FakeSource:
    def __init__(self, value, motion=0.0, online=True):
        self.frame = np.full((8, 8, 3), value, dtype=np.uint8)
        self.motion = motion
        self.online = online

    def peek(self):
        return Grab(self.frame, 0.0, self.motion) if self.online else None

    def reset_motion(self):
        pass

    def start(self):
        pass

    def stop(self):
        pass


class FakeDetector:
    def __init__(self, drone_values=(), raise_values=()):
        self.drone_values = set(drone_values)
        self.raise_values = set(raise_values)

    def detect(self, frame):
        value = int(frame[0, 0, 0])
        if value in self.raise_values:
            raise RuntimeError("boom")
        if value in self.drone_values:
            return Detections(
                np.array([[4, 4, 2, 2]], np.float32),
                np.array([0.9], np.float32),
                np.array([2], np.float32),
            )
        return Detections.empty()


class FakeTracker:
    def update(self, dets, frame):
        return tuple(
            Track(1, int(c), float(p), (0.0, 0.0, 1.0, 1.0))
            for p, c in zip(dets.conf, dets.cls, strict=True)
        )


class RecordingNotifier:
    def __init__(self):
        self.sent = []
        self.closed = False

    def submit(self, text, photo_jpeg):
        self.sent.append((text, photo_jpeg))

    def close(self):
        self.closed = True


@dataclass
class Rig:
    engine: Engine
    sources: dict
    notifier: object
    store: EventStore


def make_rig(
    values=(0, 1, 2),
    drone_values=(),
    motions=None,
    online=None,
    raise_values=(),
    budget_hz=10.0,
    confirm_hits=3,
    clock=None,
    notifier=None,
):
    cfg = parse_config(
        {"cameras": [{"id": f"cam{v}", "source": v} for v in values], "confirm_hits": confirm_hits}
    )
    sources = {
        f"cam{v}": FakeSource(v, (motions or {}).get(v, 0.0), (online or {}).get(v, True))
        for v in values
    }
    trackers = {f"cam{v}": FakeTracker() for v in values}
    notifier = notifier or RecordingNotifier()
    store = EventStore(":memory:")
    engine = Engine(
        cfg, sources, FakeDetector(drone_values, raise_values), trackers, notifier, store,
        budget_hz, clock=clock or time.monotonic,
    )
    return Rig(engine, sources, notifier, store)
