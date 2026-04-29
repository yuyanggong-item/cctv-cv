from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Response
from pydantic import BaseModel
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from cctv_cv.config import Settings
from cctv_cv.service import VisionService


settings = Settings.from_env()
service = VisionService(settings)
WEB_ROOT = settings.repo_root / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.start()
    try:
        yield
    finally:
        service.stop()


app = FastAPI(title="CCTV CV", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_ROOT / "static"), name="static")
app.mount("/artifacts", StaticFiles(directory=settings.runtime_dir), name="artifacts")


class SettingsUpdate(BaseModel):
    segmentation_enabled: bool | None = None
    motion_boxes_enabled: bool | None = None


@app.get("/", response_class=FileResponse)
async def index() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/api/health")
async def health() -> JSONResponse:
    payload = service.status_payload()
    healthy = payload["model_state"] == "ready" and payload["source_state"] in {"connected", "booting", "reconnecting"}
    return JSONResponse({"ok": healthy, **payload})


@app.get("/api/status")
async def status() -> JSONResponse:
    return JSONResponse(service.status_payload())


@app.post("/api/settings")
async def update_settings(payload: SettingsUpdate) -> JSONResponse:
    if payload.segmentation_enabled is not None:
        service.set_segmentation_enabled(payload.segmentation_enabled)
    if payload.motion_boxes_enabled is not None:
        service.set_motion_boxes_enabled(payload.motion_boxes_enabled)
    return JSONResponse(service.status_payload())


@app.get("/api/events")
async def events(limit: int = Query(default=50, ge=1, le=500)) -> JSONResponse:
    return JSONResponse({"items": service.recent_events(limit)})


@app.get("/api/frame.jpg")
async def frame_jpg() -> Response:
    return Response(content=service.frame_bytes(), media_type="image/jpeg")


@app.get("/stream.mjpg")
async def stream_mjpg() -> StreamingResponse:
    return StreamingResponse(
        service.mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )
