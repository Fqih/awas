"""Attention scheduler: choose which camera gets the next inference slot.

Pure functions only: no I/O, no model, no clock. The engine builds the
`CameraState` list and calls `pick`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class CameraState:
    cam_id: str
    age: float  # seconds since last inference; inf if never run
    motion: float  # 0..1 peak motion since last inference
    drone_track: bool
    other_track: bool
    drone_conf: float  # 0..1 last max drone confidence


@dataclass(frozen=True)
class SchedulerConfig:
    w_drone_track: float = 3.0
    w_conf: float = 1.0
    w_motion: float = 1.5
    w_other_track: float = 0.5
    w_age: float = 2.0
    age_cap: float = 2.0
    max_idle: float = 5.0
    track_min_hz: float = 5.0

    def __post_init__(self) -> None:
        for f in fields(self):
            if not math.isfinite(getattr(self, f.name)):
                raise ValueError(f"{f.name} must be finite")
        for name in ("age_cap", "max_idle", "track_min_hz"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")


def score(s: CameraState, cfg: SchedulerConfig) -> float:
    return (
        cfg.w_drone_track * s.drone_track
        + cfg.w_conf * s.drone_conf
        + cfg.w_motion * s.motion
        + cfg.w_other_track * s.other_track
        + cfg.w_age * min(s.age / cfg.age_cap, 1.0)
    )


def pick(states: Sequence[CameraState], cfg: SchedulerConfig) -> str | None:
    if not states:
        return None
    starved = [s for s in states if s.age > cfg.max_idle]
    if starved:
        return max(starved, key=lambda s: s.age).cam_id
    period = 1.0 / cfg.track_min_hz
    due = [s for s in states if s.drone_track and s.age >= period]
    if due:
        return max(due, key=lambda s: s.age).cam_id
    return max(states, key=lambda s: (score(s, cfg), s.age)).cam_id
