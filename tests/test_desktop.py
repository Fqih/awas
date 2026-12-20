import sys
import types
import urllib.request

import pytest

from awas.desktop import free_port, run
from tests.fakes import FakeDashboardEngine


def test_free_port_is_a_usable_port_number():
    assert 1024 <= free_port() <= 65535


def test_missing_pywebview_gives_a_helpful_exit(monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", None)
    with pytest.raises(SystemExit) as exc:
        run(FakeDashboardEngine())
    assert "awas[desktop]" in str(exc.value)


def test_run_opens_a_window_on_the_local_dashboard_and_cleans_up(monkeypatch):
    seen = {}
    fake = types.ModuleType("webview")

    def create_window(title, url, **kw):
        seen["url"] = url

    def start(**kw):
        with urllib.request.urlopen(seen["url"] + "/api/state", timeout=3) as r:
            seen["status"] = r.status

    fake.create_window, fake.start = create_window, start
    monkeypatch.setitem(sys.modules, "webview", fake)
    engine = FakeDashboardEngine()
    assert run(engine) == 0
    assert seen["url"].startswith("http://127.0.0.1:")
    assert seen["status"] == 200
    assert engine.started == 1 and engine.closed == 1


def test_gui_backend_failure_is_a_clean_exit_and_still_cleans_up(monkeypatch):
    fake = types.ModuleType("webview")
    fake.create_window = lambda *a, **k: None

    def start(**kw):
        raise RuntimeError("no GTK")

    fake.start = start
    monkeypatch.setitem(sys.modules, "webview", fake)
    engine = FakeDashboardEngine()
    with pytest.raises(SystemExit) as exc:
        run(engine)
    assert "awas" in str(exc.value)
    assert engine.closed == 1
