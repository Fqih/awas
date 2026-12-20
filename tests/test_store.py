import threading
from datetime import UTC, datetime

from awas.store import EventStore


def test_add_and_read_back_newest_first():
    s = EventStore(":memory:")
    s.add("cam1", 1, "Drone", 0.91, datetime(2026, 1, 1, tzinfo=UTC))
    s.add("cam2", 2, "Drone", 0.55, datetime(2026, 1, 2, tzinfo=UTC))
    rows = s.recent()
    assert [r["camera"] for r in rows] == ["cam2", "cam1"]
    assert rows[1]["ts"] == "2026-01-01T00:00:00+00:00"
    assert rows[0]["conf"] == 0.55


def test_limit_is_clamped():
    s = EventStore(":memory:")
    for i in range(3):
        s.add("c", i, "Drone", 0.5)
    assert len(s.recent(limit=2)) == 2
    assert len(s.recent(limit=0)) == 1
    assert len(s.recent(limit=10_000)) == 3


def test_hostile_text_is_stored_not_executed():
    s = EventStore(":memory:")
    s.add("c'); DROP TABLE events;--", 1, "Drone", 0.5)
    assert s.recent()[0]["camera"] == "c'); DROP TABLE events;--"


def test_file_store_is_created_and_persists(tmp_path):
    path = tmp_path / "sub" / "awas.db"
    s = EventStore(path)
    s.add("c", 1, "Drone", 0.5)
    s.close()
    assert len(EventStore(path).recent()) == 1


def test_concurrent_writers_do_not_lose_rows():
    s = EventStore(":memory:")

    def work():
        for i in range(25):
            s.add("c", i, "Drone", 0.5)

    threads = [threading.Thread(target=work) for _ in range(4)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert len(s.recent(limit=500)) == 100
