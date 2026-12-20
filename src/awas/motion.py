"""Cheap frame-difference motion score, used only as an attention hint."""

from __future__ import annotations

import cv2
import numpy as np


class MotionMeter:
    def __init__(
        self,
        saturation: float = 0.01,
        size: tuple[int, int] = (160, 120),
        pixel_delta: int = 25,
    ) -> None:
        self._saturation = saturation
        self._size = size
        self._delta = pixel_delta
        self._prev: np.ndarray | None = None

    def score(self, frame: np.ndarray | None) -> float:
        if frame is None or frame.size == 0:
            return 0.0
        small = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        prev, self._prev = self._prev, gray
        if prev is None:
            return 0.0
        changed = np.count_nonzero(cv2.absdiff(gray, prev) > self._delta)
        return min(1.0, changed / gray.size / self._saturation)
