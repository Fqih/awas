import logging
import threading
import time

import numpy as np

from awas.capture import CameraSource
from tests.fakes import FakeCap, ScriptedMotion, wait_for

URL = "rtsp://user:secret@host/stream"


def img(v):
    return np.full((4, 4, 3), v, np.uint8)


def make(open_fn, motion=None, **kw):
    src = CameraSource("c", URL, motion or ScriptedMotion([]), open_fn=open_fn, retry_s=0.01, **kw)
    src.start()
    return src


def test_publishes_latest_frame_and_motion_peak():
    src = make(
        lambda s: FakeCap([img(1), img(2), img(3)], loop_last=True),
        ScriptedMotion([0.2, 0.7, 0.1]),
    )
    try:
        assert wait_for(lambda: (g := src.peek()) is not None and g.frame[0, 0, 0] == 3)
        assert src.peek().motion == 0.7
        src.reset_motion()
        assert wait_for(lambda: src.peek().motion == 0.0)
    finally:
        src.stop()


def test_reconnects_after_read_failure():
    caps = [FakeCap([img(1)]), FakeCap([img(2)], loop_last=True)]
    opened = []

    def open_fn(source):
        opened.append(source)
        return caps[min(len(opened) - 1, 1)]

    src = make(open_fn)
    try:
        assert wait_for(lambda: (g := src.peek()) is not None and g.frame[0, 0, 0] == 2)
        assert len(opened) >= 2
    finally:
        src.stop()


def test_retries_when_the_camera_does_not_open():
    caps = [FakeCap([], opened=False), FakeCap([img(5)], loop_last=True)]
    count = []

    def open_fn(source):
        count.append(1)
        return caps[min(len(count) - 1, 1)]

    src = make(open_fn)
    try:
        assert wait_for(lambda: src.peek() is not None)
    finally:
        src.stop()


def test_camera_that_never_opens_is_offline_not_an_error():
    src = make(lambda s: FakeCap([], opened=False))
    try:
        time.sleep(0.1)
        assert src.peek() is None
    finally:
        src.stop()


class BlockingCap:
    def __init__(self, frame, gate):
        self._frame, self._gate, self._sent = frame, gate, False

    def isOpened(self):
        return True

    def read(self):
        if not self._sent:
            self._sent = True
            return True, self._frame
        self._gate.wait(5)
        return False, None

    def release(self):
        pass


def test_stalled_stream_goes_stale():
    gate, now = threading.Event(), [0.0]
    src = CameraSource(
        "c", 0, ScriptedMotion([]), open_fn=lambda s: BlockingCap(img(1), gate),
        clock=lambda: now[0], stale_s=5.0,
    )
    src.start()
    try:
        assert wait_for(lambda: src.peek() is not None)
        now[0] = 100.0
        assert src.peek() is None
    finally:
        gate.set()
        src.stop()


def test_source_url_and_exception_text_are_never_logged(caplog):
    def open_fn(source):
        raise RuntimeError(f"cannot open {source}")

    with caplog.at_level(logging.INFO):
        src = make(open_fn)
        time.sleep(0.1)
        src.stop()
    assert "secret" not in caplog.text
    assert "rtsp" not in caplog.text


def test_source_can_be_restarted_after_stop():
    src = make(lambda s: FakeCap([img(1)], loop_last=True))
    assert wait_for(lambda: src.peek() is not None)
    src.stop()
    src.start()
    try:
        assert wait_for(lambda: src.peek() is not None)
    finally:
        src.stop()
