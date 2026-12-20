"""Detection result type and the single shared YOLO detector."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Detections:
    xywh: np.ndarray  # (N, 4) float32: center x, center y, width, height in pixels
    conf: np.ndarray  # (N,)
    cls: np.ndarray  # (N,)

    @staticmethod
    def empty() -> Detections:
        return Detections(
            np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        )

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> Detections:
        return Detections(self.xywh[mask], self.conf[mask], self.cls[mask])

    @property
    def xyxy(self) -> np.ndarray:
        cx, cy, w, h = self.xywh.T
        return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> Detections: ...


class YoloDetector:
    """One shared model instance. Call from a single thread only."""

    def __init__(self, model_path: str, imgsz: int, conf: float) -> None:
        from ultralytics import YOLO  # lazy: heavy, optional `detect` extra

        self._model = YOLO(model_path, task="detect")
        self._imgsz = imgsz
        self._conf = conf

    def detect(self, frame: np.ndarray) -> Detections:
        result = self._model.predict(frame, imgsz=self._imgsz, conf=self._conf, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return Detections.empty()
        return Detections(
            boxes.xywh.cpu().numpy().astype(np.float32),
            boxes.conf.cpu().numpy().astype(np.float32),
            boxes.cls.cpu().numpy().astype(np.float32),
        )


def measure_budget_hz(
    detector: Detector,
    frame: np.ndarray,
    runs: int = 10,
    headroom: float = 0.8,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """Inference budget in Hz: `headroom / mean latency`, after one warm-up call."""
    detector.detect(frame)
    start = clock()
    for _ in range(runs):
        detector.detect(frame)
    latency = max((clock() - start) / runs, 1e-6)
    return headroom / latency
