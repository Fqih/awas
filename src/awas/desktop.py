"""Desktop shell: the local dashboard inside a native window (pywebview)."""

from __future__ import annotations

import logging
import socket
import threading
import time

import uvicorn

from awas.server import create_app

log = logging.getLogger(__name__)

_NO_WEBVIEW = (
    "Desktop mode needs pywebview. Install it with: pip install 'awas[desktop]' "
    "(on Raspberry Pi OS also: sudo apt install python3-gi gir1.2-webkit2-4.1). "
    "Or run `awas` and open http://127.0.0.1:8000 in a browser."
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run(engine, title: str = "Awas") -> int:
    try:
        import webview
    except ImportError as exc:
        raise SystemExit(_NO_WEBVIEW) from exc

    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(engine), host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, name="dashboard", daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        if not server.started:
            raise SystemExit("dashboard server did not start")
        engine.start()
        webview.create_window(title, f"http://127.0.0.1:{port}", width=1200, height=780)
        try:
            webview.start()
        except Exception as exc:
            raise SystemExit(
                f"could not open the desktop window ({type(exc).__name__}). "
                "Run `awas` and use a browser instead."
            ) from exc
        return 0
    finally:
        server.should_exit = True
        thread.join(timeout=3)
        engine.close()
