"""Engine: wires sources, scheduler, detector, trackers, alerts and the event store."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from awas.alerts import AlertGate, Notifier, format_alert
from awas.capture import Grab
from awas.config import Config
from awas.detector import Detector
from awas.render import draw_tracks, to_jpeg
from awas.scheduler import CameraState, pick
from awas.store import EventStore
from awas.tracker import Track

log = logging.getLogger(__name__)
HZ_WINDOW_S = 5.0


MIN_BUDGET_HZ = 0.5


def adjust_budget(current: float, ceiling: float, step_s: float) -> float:
    """Lower the budget when a step (smoothed) eats the period, recover slowly when idle."""
    period = 1.0 / current
    if step_s > 0.9 * period:
        return max(MIN_BUDGET_HZ, 0.8 / step_s)
    if step_s < 0.5 * period:
        return min(ceiling, current * 1.1)
    return current


@dataclass(frozen=True)
class CamRuntime:
    last_infer: float | None = None
    last_ts: float | None = None  # capture timestamp of the last frame we ran on
    drone_track: bool = False
    other_track: bool = False
    drone_conf: float = 0.0
    tracks: tuple[Track, ...] = ()
    infer_count: int = 0
    errors: int = 0


class Engine:
    def __init__(
        self,
        cfg: Config,
        sources: Mapping,
        detector: Detector,
        trackers: Mapping,
        notifier: Notifier,
        store: EventStore,
        budget_hz: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = cfg
        self._sources = sources
        self._detector = detector
        self._trackers = trackers
        self._notifier = notifier
        self._store = store
        self._budget_hz = budget_hz
        self._clock = clock
        self._gate = AlertGate(cfg.drone_class, cfg.confirm_hits)
        self._rt = {cam_id: CamRuntime() for cam_id in sources}
        self._times = {cam_id: deque(maxlen=64) for cam_id in sources}
        self._focus: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._life = threading.Lock()

    # -- scheduling -------------------------------------------------------

    def step(self, now: float | None = None) -> str | None:
        now = self._clock() if now is None else now
        states, grabs = [], {}
        for cam_id, src in self._sources.items():
            grab = src.peek()
            if grab is None:
                continue
            rt = self._rt[cam_id]
            if rt.last_ts is not None and grab.ts <= rt.last_ts:
                continue  # no new frame since the last inference: do not re-run on it
            grabs[cam_id] = grab
            age = float("inf") if rt.last_infer is None else now - rt.last_infer
            states.append(
                CameraState(cam_id, age, grab.motion, rt.drone_track, rt.other_track, rt.drone_conf)
            )
        cam_id = pick(states, self._cfg.scheduler)
        if cam_id is None:
            return None
        with self._lock:
            self._focus = cam_id
        self._infer(cam_id, grabs[cam_id], now)
        return cam_id

    def _infer(self, cam_id: str, grab: Grab, now: float) -> None:
        rt = self._rt[cam_id]
        try:
            dets = self._detector.detect(grab.frame)
            tracks = tuple(self._trackers[cam_id].update(dets, grab.frame))
        except Exception:
            log.exception("inference failed on %s", cam_id)
            with self._lock:  # still mark as served so a failing camera cannot starve the rest
                self._rt[cam_id] = replace(
                    rt, last_infer=now, last_ts=grab.ts, drone_track=False, other_track=False, drone_conf=0.0,
                    tracks=(), errors=rt.errors + 1,
                )
            self._sources[cam_id].reset_motion()
            return
        drones = [t for t in tracks if t.cls == self._cfg.drone_class]
        # Unconfirmed drone detections also attract attention, so a new track gets the
        # follow-up inferences it needs to be confirmed.
        raw = dets.cls == self._cfg.drone_class
        raw_conf = float(dets.conf[raw].max()) if raw.any() else 0.0
        with self._lock:
            self._rt[cam_id] = replace(
                rt,
                last_infer=now,
                last_ts=grab.ts,
                drone_track=bool(drones) or bool(raw.any()),
                other_track=len(drones) < len(tracks),
                drone_conf=max(max((t.conf for t in drones), default=0.0), raw_conf),
                tracks=tracks,
                infer_count=rt.infer_count + 1,
            )
            self._times[cam_id].append(now)
        self._sources[cam_id].reset_motion()
        for track in self._gate.update(cam_id, tracks):
            self._alert(cam_id, track, grab.frame, tracks)

    def _alert(
        self, cam_id: str, track: Track, frame: np.ndarray, tracks: tuple[Track, ...]
    ) -> None:
        name = self._cfg.classes.get(track.cls, f"class_{track.cls}")
        try:
            self._store.add(cam_id, track.track_id, name, track.conf)
        except Exception:
            log.exception("could not store event for %s", cam_id)
        try:
            jpeg = to_jpeg(draw_tracks(frame, tracks, self._cfg.classes))
            self._notifier.submit(format_alert(cam_id, name, track.track_id, track.conf), jpeg)
        except Exception:
            log.exception("could not submit alert for %s", cam_id)

    # -- lifecycle --------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._life:
            if self.running:
                return
            for src in self._sources.values():
                src.start()
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._loop, args=(self._stop,), name="engine", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        with self._life:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=5)
                self._thread = None
            for src in self._sources.values():
                src.stop()

    def close(self) -> None:
        self.stop()
        self._notifier.close()
        self._store.close()

    def _loop(self, stop: threading.Event) -> None:
        ceiling = self._budget_hz
        smoothed: float | None = None
        while not stop.is_set():
            began = time.monotonic()
            try:
                self.step()
            except Exception:
                log.exception("engine step failed")
            elapsed = time.monotonic() - began
            smoothed = elapsed if smoothed is None else 0.7 * smoothed + 0.3 * elapsed
            budget = adjust_budget(self._budget_hz, ceiling, smoothed)
            if budget != self._budget_hz:
                log.log(
                    logging.WARNING if budget < self._budget_hz else logging.INFO,
                    "inference budget %.1f -> %.1f Hz (step %.0f ms)",
                    self._budget_hz, budget, smoothed * 1000,
                )
                self._budget_hz = budget
            stop.wait(max(0.0, 1.0 / self._budget_hz - elapsed))

    # -- read side (dashboard) -------------------------------------------

    def has_camera(self, cam_id: str) -> bool:
        return cam_id in self._sources

    def recent_events(self, limit: int = 50) -> list[dict]:
        return self._store.recent(limit)

    def render_jpeg(self, cam_id: str) -> bytes | None:
        grab = self._sources[cam_id].peek()
        if grab is None:
            return None
        with self._lock:
            tracks = self._rt[cam_id].tracks
        return to_jpeg(draw_tracks(grab.frame, tracks, self._cfg.classes))

    def snapshot(self) -> dict:
        now = self._clock()
        with self._lock:
            runtimes = dict(self._rt)
            times = {cam_id: list(v) for cam_id, v in self._times.items()}
            focus = self._focus
        cameras = []
        for cam_id, src in self._sources.items():
            rt = runtimes[cam_id]
            recent = [t for t in times[cam_id] if now - t <= HZ_WINDOW_S]
            cameras.append(
                {
                    "id": cam_id,
                    "online": src.peek() is not None,
                    "age": None if rt.last_infer is None else round(now - rt.last_infer, 2),
                    "hz": round(len(recent) / HZ_WINDOW_S, 2),
                    "inferences": rt.infer_count,
                    "errors": rt.errors,
                    "drone": any(t.cls == self._cfg.drone_class for t in rt.tracks),
                    "focused": cam_id == focus,
                    "tracks": [
                        {
                            "id": t.track_id,
                            "class": self._cfg.classes.get(t.cls, str(t.cls)),
                            "conf": round(t.conf, 2),
                        }
                        for t in rt.tracks
                    ],
                }
            )
        return {
            "running": self.running,
            "budget_hz": round(self._budget_hz, 2),
            "focus": focus,
            "cameras": cameras,
        }
