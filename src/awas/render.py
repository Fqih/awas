"""Draw tracks on a frame and encode it as JPEG."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import cv2
import numpy as np

from awas.tracker import Track

_PALETTE = [(255, 160, 0), (0, 200, 120), (0, 176, 255), (200, 120, 255)]  # BGR


def draw_tracks(
    frame: np.ndarray, tracks: Iterable[Track], classes: Mapping[int, str]
) -> np.ndarray:
    out = frame.copy()
    for t in tracks:
        x1, y1, x2, y2 = (int(v) for v in t.xyxy)
        color = _PALETTE[t.cls % len(_PALETTE)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{t.track_id} {classes.get(t.cls, t.cls)} {t.conf:.2f}"
        cv2.putText(
            out, label, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
    return out


def to_jpeg(frame: np.ndarray, quality: int = 70, max_width: int = 640) -> bytes:
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg encoding failed")
    return buf.tobytes()
