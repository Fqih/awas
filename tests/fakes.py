"""Small fakes shared by capture tests."""

from __future__ import annotations

import time


def wait_for(cond, timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


class FakeCap:
    """cv2.VideoCapture stand-in. Yields `frames`, then fails (or repeats the last one)."""

    def __init__(self, frames, opened: bool = True, loop_last: bool = False) -> None:
        self._frames = list(frames)
        self._last = None
        self._opened = opened
        self._loop_last = loop_last
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if self._frames:
            self._last = self._frames.pop(0)
            return True, self._last
        if self._loop_last and self._last is not None:
            time.sleep(0.005)
            return True, self._last
        return False, None

    def release(self) -> None:
        self.released = True


class ScriptedMotion:
    """MotionMeter stand-in returning scripted scores, then 0.0."""

    def __init__(self, values) -> None:
        self._values = list(values)

    def score(self, frame) -> float:
        return self._values.pop(0) if self._values else 0.0
