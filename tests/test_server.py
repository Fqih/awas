import socket
import threading
import time

import pytest
from fastapi.testclient import TestClient

from awas.desktop import free_port
from awas.server import create_app, make_server
from tests.fakes import FakeDashboardEngine


@pytest.fixture
def engine():
    return FakeDashboardEngine()


@pytest.fixture
def client(engine):
    return TestClient(create_app(engine), base_url="http://127.0.0.1")


def test_state_returns_the_snapshot(client):
    body = client.get("/api/state").json()
    assert body["focus"] == "cam0" and body["budget_hz"] == 9.0


def test_events_passes_limit_and_rejects_bad_limits(client, engine):
    assert client.get("/api/events?limit=7").json() == [{"id": 1, "camera": "cam0"}]
    assert engine.limit == 7
    assert client.get("/api/events?limit=0").status_code == 422
    assert client.get("/api/events?limit=501").status_code == 422


def test_snapshot_jpeg_ok_unknown_and_offline(client):
    ok = client.get("/api/cameras/cam0/snapshot.jpg")
    assert ok.status_code == 200 and ok.headers["content-type"] == "image/jpeg"
    assert client.get("/api/cameras/nope/snapshot.jpg").status_code == 404
    assert client.get("/api/cameras/off/snapshot.jpg").status_code == 503


def test_stream_for_unknown_camera_is_404(client):
    assert client.get("/api/cameras/nope/stream").status_code == 404


def test_post_without_header_is_forbidden(client, engine):
    assert client.post("/api/start").status_code == 403
    assert client.post("/api/stop", headers={"X-Awas": "0"}).status_code == 403
    assert engine.started == 0 and engine.stopped == 0


def test_post_with_header_starts_and_stops(client, engine):
    assert client.post("/api/start", headers={"X-Awas": "1"}).status_code == 200
    assert client.post("/api/stop", headers={"X-Awas": "1"}).status_code == 200
    assert engine.started == 1 and engine.stopped == 1


def test_index_and_favicon_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "<title>Awas</title>" in page.text
    assert client.get("/static/favicon.svg").status_code == 200


def test_security_headers_are_present(client):
    h = client.get("/api/state").headers
    assert h["x-content-type-options"] == "nosniff"
    assert h["x-frame-options"] == "DENY"
    assert "default-src 'self'" in h["content-security-policy"]


def test_api_docs_are_not_exposed(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_foreign_host_header_is_rejected_against_dns_rebinding(engine):
    app = create_app(engine)
    evil = TestClient(app, base_url="http://evil.example")
    assert evil.get("/api/state").status_code == 400
    assert TestClient(app, base_url="http://localhost").get("/api/state").status_code == 200


def test_allowed_hosts_can_be_opened_up_for_lan_mode(engine):
    app = create_app(engine, allowed_hosts=["*"])
    assert TestClient(app, base_url="http://192.168.1.5").get("/api/state").status_code == 200


def test_shutdown_is_prompt_with_an_open_mjpeg_stream(engine):
    port = free_port()
    server = make_server(create_app(engine), "127.0.0.1", port)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started
    with socket.create_connection(("127.0.0.1", port), timeout=3) as conn:
        conn.sendall(
            b"GET /api/cameras/cam0/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        )
        conn.recv(1024)  # stream is live and stays open
        server.should_exit = True
        thread.join(timeout=6)
        assert not thread.is_alive()
