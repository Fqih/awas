"""Per-camera capture thread: keeps only the latest frame plus a motion peak."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from awas.motion import MotionMeter

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Grab:
    frame: np.ndarray
    ts: float
    motion: float  # peak since the last reset_motion()


def open_capture(source: int | str):
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class CameraSource:
    def __init__(
        self,
        cam_id: str,
        source: int | str,
        motion: MotionMeter,
        open_fn: Callable = open_capture,
        clock: Callable[[], float] = time.monotonic,
        retry_s: float = 2.0,
        stale_s: float = 5.0,
    ) -> None:
        self.cam_id = cam_id
        self._source = source
        self._motion = motion
        self._open = open_fn
        self._clock = clock
        self._retry_s = retry_s
        self._stale_s = stale_s
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._peak = 0.0
        self._down = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._life = threading.Lock()

    def start(self) -> None:
        with self._life:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(self._stop,), name=f"capture-{self.cam_id}", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        with self._life:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=2)
                self._thread = None

    def peek(self) -> Grab | None:
        with self._lock:
            if self._frame is None or self._clock() - self._ts > self._stale_s:
                return None
            return Grab(self._frame, self._ts, self._peak)

    def reset_motion(self) -> None:
        with self._lock:
            self._peak = 0.0

    def _go_offline(self, reason: str) -> None:
        with self._lock:
            self._frame = None
            self._peak = 0.0
        if not self._down:
            log.warning("camera %s offline: %s", self.cam_id, reason)
            self._down = True

    def _try_open(self):
        try:
            cap = self._open(self._source)
        except Exception as exc:  # exception text may contain the source URL (credentials)
            self._go_offline(f"open failed ({type(exc).__name__})")
            return None
        if cap is None or not cap.isOpened():
            self._go_offline("cannot open")
            return None
        if self._down:
            log.info("camera %s back online", self.cam_id)
            self._down = False
        return cap

    def _run(self, stop: threading.Event) -> None:
        cap = None
        while not stop.is_set():
            if cap is None:
                cap = self._try_open()
                if cap is None:
                    stop.wait(self._retry_s)
                    continue
            try:
                ok, frame = cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                cap.release()
                cap = None
                self._go_offline("read failed")
                stop.wait(self._retry_s)
                continue
            motion = self._motion.score(frame)
            with self._lock:
                self._frame = frame
                self._ts = self._clock()
                self._peak = max(self._peak, motion)
        if cap is not None:
            cap.release()
