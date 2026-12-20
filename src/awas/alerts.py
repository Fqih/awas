"""Alert policy (3 consecutive hits, once per track) and the Telegram worker."""

from __future__ import annotations

import logging
import os
import queue
import threading
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import Protocol

import requests

from awas.tracker import Track

log = logging.getLogger(__name__)


class AlertGate:
    def __init__(self, drone_class: int, confirm_hits: int = 3) -> None:
        self._drone_class = drone_class
        self._need = confirm_hits
        self._hits: dict[tuple[str, int], int] = {}
        self._sent: set[tuple[str, int]] = set()  # kept forever: IDs are never reused

    def update(self, cam_id: str, tracks: Iterable[Track]) -> tuple[Track, ...]:
        drones = [t for t in tracks if t.cls == self._drone_class]
        live = {(cam_id, t.track_id) for t in drones}
        self._hits = {k: v for k, v in self._hits.items() if k[0] != cam_id or k in live}
        fresh = []
        for t in drones:
            key = (cam_id, t.track_id)
            self._hits = {**self._hits, key: self._hits.get(key, 0) + 1}
            if self._hits[key] >= self._need and key not in self._sent:
                self._sent = self._sent | {key}
                fresh.append(t)
        return tuple(fresh)


def format_alert(
    cam_id: str, class_name: str, track_id: int, conf: float, when: datetime | None = None
) -> str:
    when = when or datetime.now(UTC)
    return (
        "DRONE ALERT\n"
        f"Camera: {cam_id}\n"
        f"Class: {class_name}\n"
        f"Track: #{track_id}\n"
        f"Confidence: {conf:.2f}\n"
        f"Time: {when:%Y-%m-%d %H:%M:%S} UTC"
    )


class Notifier(Protocol):
    def submit(self, text: str, photo_jpeg: bytes | None) -> None: ...

    def close(self) -> None: ...


class NullNotifier:
    def submit(self, text: str, photo_jpeg: bytes | None) -> None:
        log.info("alert (telegram not configured): %s", text.replace("\n", " | "))

    def close(self) -> None:
        pass


class TelegramNotifier:
    def __init__(
        self,
        token: str,
        chat_id: str,
        post: Callable = requests.post,
        maxsize: int = 20,
    ) -> None:
        self._base = f"https://api.telegram.org/bot{token}"
        self._chat_id = chat_id
        self._post = post
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._run, name="telegram", daemon=True)
        self._thread.start()

    def submit(self, text: str, photo_jpeg: bytes | None) -> None:
        try:
            self._queue.put_nowait((text, photo_jpeg))
        except queue.Full:
            log.warning("alert queue full, dropping alert")

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._send(*item)
            except Exception as exc:  # never log exc text: requests puts the URL (token) in it
                log.warning("telegram send failed: %s", type(exc).__name__)

    def _send(self, text: str, photo: bytes | None) -> None:
        if photo is not None:
            resp = self._post(
                f"{self._base}/sendPhoto",
                data={"chat_id": self._chat_id, "caption": text},
                files={"photo": ("drone.jpg", photo, "image/jpeg")},
                timeout=10,
            )
        else:
            resp = self._post(
                f"{self._base}/sendMessage",
                data={"chat_id": self._chat_id, "text": text},
                timeout=10,
            )
        if not resp.ok:
            log.warning("telegram returned HTTP %s", resp.status_code)


def notifier_from_env(env: Mapping[str, str] = os.environ) -> Notifier:
    token, chat_id = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log.warning("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set; alerts are only logged")
        return NullNotifier()
    return TelegramNotifier(token, chat_id)
