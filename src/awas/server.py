"""Dashboard server: JSON state, MJPEG streams and one static page."""

from __future__ import annotations

import asyncio
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

WEB = Path(__file__).parent / "web"
STREAM_PERIOD_S = 0.2  # 5 fps per viewer keeps a Pi usable
CSP = (
    "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
)


def require_awas_header(x_awas: str | None = Header(default=None)) -> None:
    # A cross-site form or fetch cannot set a custom header without a CORS preflight.
    if x_awas != "1":
        raise HTTPException(status_code=403, detail="missing X-Awas header")


LOCAL_HOSTS = ("127.0.0.1", "localhost")


def make_server(app: FastAPI, host: str, port: int) -> uvicorn.Server:
    return uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=2))


def create_app(engine, allowed_hosts=LOCAL_HOSTS) -> FastAPI:
    app = FastAPI(title="Awas", docs_url=None, redoc_url=None, openapi_url=None)
    # Rejects a foreign Host header, so DNS rebinding cannot reach the local dashboard.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = CSP
        return response

    def known(cam_id: str) -> None:
        if not engine.has_camera(cam_id):
            raise HTTPException(status_code=404, detail="unknown camera")

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/state")
    def state():
        return engine.snapshot()

    @app.get("/api/events")
    def events(limit: int = Query(50, ge=1, le=500)):
        return engine.recent_events(limit)

    @app.post("/api/start", dependencies=[Depends(require_awas_header)])
    def start():
        engine.start()
        return {"running": True}

    @app.post("/api/stop", dependencies=[Depends(require_awas_header)])
    def stop():
        engine.stop()
        return {"running": False}

    @app.get("/api/cameras/{cam_id}/snapshot.jpg")
    def snapshot(cam_id: str):
        known(cam_id)
        jpeg = engine.render_jpeg(cam_id)
        if jpeg is None:
            raise HTTPException(status_code=503, detail="camera offline")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/cameras/{cam_id}/stream")
    async def stream(cam_id: str):
        known(cam_id)

        async def frames():
            while True:
                jpeg = await asyncio.to_thread(engine.render_jpeg, cam_id)
                if jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                await asyncio.sleep(STREAM_PERIOD_S)

        return StreamingResponse(
            frames(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    return app
