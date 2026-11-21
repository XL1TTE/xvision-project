"""Web dashboard app factory + launcher (client 2, spawned by `xvision dashboard`)."""
from __future__ import annotations

import asyncio
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .api import bind_loop, events_hub, live, router
from .mutex import NamedMutex, SERVER_MUTEX_NAME

# mutex held for the whole dashboard lifetime; OS releases it on process death
_server_mutex: NamedMutex | None = None


def _static_dir() -> Path:
    """Built SPA, owned by the package (frontend builds into web/static)."""
    return Path(__file__).resolve().parent / "static"


def create_app() -> FastAPI:
    app = FastAPI(title="xvision", version="0.1.0")
    app.include_router(router)
    # inference router (live endpoints + /ws/live) joins here in Part B

    @app.on_event("startup")
    async def _startup() -> None:
        loop = asyncio.get_running_loop()
        bind_loop(loop)

        # Windows proactor: client disconnects raise ConnectionResetError inside
        # transport callbacks; silence that one noise source, keep the rest.
        def _suppress_connection_reset(l, context):
            if isinstance(context.get("exception"), ConnectionResetError):
                return
            loop.default_exception_handler(context)

        loop.set_exception_handler(_suppress_connection_reset)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws/forge")
    async def forge_events(ws: WebSocket) -> None:
        await events_hub.connect(ws)
        try:
            while True:
                await ws.receive_text()  # keepalive/pings; content ignored
        except WebSocketDisconnect:
            await events_hub.disconnect(ws)

    @app.websocket("/ws/live")
    async def live_events(ws: WebSocket) -> None:
        await ws.accept()
        await live.add_subscriber(ws)
        try:
            while True:
                await ws.receive_text()  # keepalive/pings; content ignored
        except WebSocketDisconnect:
            pass
        finally:
            live.remove_subscriber(ws)

    static = _static_dir()
    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="frontend")
    else:
        @app.get("/")
        def index() -> PlainTextResponse:
            return PlainTextResponse(
                "xvision backend is running. The frontend build is missing — run "
                "`npm install && npm run build` inside frontend/ (it outputs into "
                "src/xvision/web/static), then restart the dashboard."
            )

    return app


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    global _server_mutex
    mutex = NamedMutex(SERVER_MUTEX_NAME)
    if not mutex.acquire():
        print("xvision dashboard is already running on this machine.\nOnly one dashboard instance is allowed.")
        raise SystemExit(1)
    _server_mutex = mutex  # held for process lifetime

    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level="info")
