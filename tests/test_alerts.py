import logging
import threading
import time
from datetime import UTC, datetime

from awas.alerts import (
    AlertGate,
    NullNotifier,
    TelegramNotifier,
    format_alert,
    notifier_from_env,
)
from awas.tracker import Track

DRONE = 2


def t(track_id=1, cls=DRONE, conf=0.9):
    return Track(track_id, cls, conf, (0.0, 0.0, 10.0, 10.0))


def test_no_alert_before_three_consecutive_hits():
    g = AlertGate(DRONE, 3)
    assert g.update("c", [t()]) == ()
    assert g.update("c", [t()]) == ()


def test_alert_on_third_hit_then_only_once():
    g = AlertGate(DRONE, 3)
    g.update("c", [t()])
    g.update("c", [t()])
    assert [x.track_id for x in g.update("c", [t()])] == [1]
    assert g.update("c", [t()]) == ()


def test_non_drone_classes_never_alert():
    g = AlertGate(DRONE, 1)
    assert g.update("c", [t(cls=1)]) == ()


def test_miss_resets_the_hit_count():
    g = AlertGate(DRONE, 3)
    g.update("c", [t()])
    g.update("c", [t()])
    g.update("c", [])
    g.update("c", [t()])
    assert g.update("c", [t()]) == ()
    assert len(g.update("c", [t()])) == 1


def test_flicker_after_alert_does_not_alert_again():
    g = AlertGate(DRONE, 2)
    g.update("c", [t()])
    assert len(g.update("c", [t()])) == 1
    g.update("c", [])
    g.update("c", [t()])
    assert g.update("c", [t()]) == ()


def test_cameras_are_independent():
    g = AlertGate(DRONE, 2)
    g.update("a", [t()])
    g.update("b", [t()])
    assert len(g.update("a", [t()])) == 1
    assert len(g.update("b", [t()])) == 1


def test_one_cameras_miss_does_not_reset_another():
    g = AlertGate(DRONE, 2)
    g.update("a", [t()])
    g.update("b", [])
    assert len(g.update("a", [t()])) == 1


def test_format_alert_contains_the_facts():
    when = datetime(2026, 12, 20, 8, 30, 0, tzinfo=UTC)
    text = format_alert("cam1", "Drone", 7, 0.834, when)
    assert "cam1" in text and "#7" in text and "0.83" in text
    assert "2026-12-20 08:30:00 UTC" in text


class Resp:
    ok = True
    status_code = 200


def make(post):
    return TelegramNotifier("TOKEN123", "42", post=post)


def test_photo_alert_uses_send_photo_with_caption():
    calls, done = [], threading.Event()

    def post(url, **kw):
        calls.append((url, kw))
        done.set()
        return Resp()

    n = make(post)
    n.submit("hello", b"jpg")
    assert done.wait(2)
    n.close()
    url, kw = calls[0]
    assert url.endswith("/sendPhoto")
    assert kw["data"] == {"chat_id": "42", "caption": "hello"}
    assert kw["files"]["photo"][1] == b"jpg"


def test_text_only_alert_uses_send_message():
    calls, done = [], threading.Event()

    def post(url, **kw):
        calls.append((url, kw))
        done.set()
        return Resp()

    n = make(post)
    n.submit("hello", None)
    assert done.wait(2)
    n.close()
    assert calls[0][0].endswith("/sendMessage")
    assert calls[0][1]["data"]["text"] == "hello"


def test_submit_does_not_block_on_a_slow_network():
    release, calls = threading.Event(), []

    def post(url, **kw):
        release.wait(2)
        calls.append(url)
        return Resp()

    n = make(post)
    start = time.monotonic()
    n.submit("a", None)
    assert time.monotonic() - start < 0.2
    release.set()
    n.close()
    assert len(calls) == 1


def test_failed_send_keeps_worker_alive_and_never_logs_the_token(caplog):
    attempts = []

    def post(url, **kw):
        attempts.append(url)
        if len(attempts) == 1:
            raise RuntimeError(f"connection failed for {url}")
        return Resp()

    n = make(post)
    with caplog.at_level(logging.WARNING):
        n.submit("a", None)
        n.submit("b", None)
        n.close()
    assert len(attempts) == 2
    assert "TOKEN123" not in caplog.text


def test_http_error_status_is_logged_without_token(caplog):
    class Bad:
        ok = False
        status_code = 401

    n = make(lambda url, **kw: Bad())
    with caplog.at_level(logging.WARNING):
        n.submit("a", None)
        n.close()
    assert "401" in caplog.text
    assert "TOKEN123" not in caplog.text


def test_full_queue_drops_instead_of_blocking():
    release = threading.Event()

    def post(url, **kw):
        release.wait(2)
        return Resp()

    n = TelegramNotifier("T", "1", post=post, maxsize=1)
    for _ in range(5):
        n.submit("x", None)  # must never raise or block
    release.set()
    n.close()


def test_notifier_from_env_without_credentials_is_null():
    assert isinstance(notifier_from_env({}), NullNotifier)
    assert isinstance(notifier_from_env({"TELEGRAM_BOT_TOKEN": "x"}), NullNotifier)


def test_notifier_from_env_with_credentials_is_telegram():
    n = notifier_from_env({"TELEGRAM_BOT_TOKEN": "x", "TELEGRAM_CHAT_ID": "1"})
    assert isinstance(n, TelegramNotifier)
    n.close()
