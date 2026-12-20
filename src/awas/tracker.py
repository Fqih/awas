"""One ByteTrack instance per camera, using the tracker bundled with ultralytics."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from awas.detector import Detections


@dataclass(frozen=True)
class Track:
    track_id: int
    cls: int
    conf: float
    xyxy: tuple[float, float, float, float]


class CameraTracker:
    def __init__(
        self,
        high: float = 0.5,
        low: float = 0.1,
        new: float = 0.5,
        buffer: int = 30,
        match: float = 0.8,
    ) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker  # lazy: optional extra

        args = SimpleNamespace(
            track_high_thresh=high,
            track_low_thresh=low,
            new_track_thresh=new,
            track_buffer=buffer,
            match_thresh=match,
            fuse_score=True,
        )
        self._bt = BYTETracker(args)

    def update(self, dets: Detections, frame: np.ndarray) -> tuple[Track, ...]:
        rows = self._bt.update(dets, frame)
        return tuple(
            Track(
                int(r[4]),
                int(r[6]),
                float(r[5]),
                (float(r[0]), float(r[1]), float(r[2]), float(r[3])),
            )
            for r in rows
        )
