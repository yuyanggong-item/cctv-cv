# CCTV CV

This repo turns the proven TP-Link CCTV setup into a local object-detection and movement-tracking service.

It follows the conclusions from `~/yuyang/test/tp-link`:

- use the direct camera RTSP feed as the primary CV source
- keep the TP-Link server API as the metadata and control path
- avoid browser HLS as the inference source

By default the app reuses `~/yuyang/test/tp-link/.env`, builds the direct RTSP URL from `TPLINK_CAMERA_*`, downloads a CPU-friendly YOLOX ONNX model, tracks detections over time, stores events in SQLite, and serves a live operator page with overlay trails.

## What It Does

- reads the direct camera feed from `192.168.1.60`
- runs object detection on sampled frames with OpenCV DNN
- optionally expands into indoor demo classes for per-object foreground masks on the frontend
- draws simple CV2 motion cells so local scene movement is visible even without detector hits
- maintains stable track IDs with motion trails
- stores start/end events in `runtime/events.db`
- saves evidence frames in `runtime/snapshots/`
- serves a live MJPEG operator view and JSON APIs
- records per-track evidence image sequences and can assemble short MP4 clips

## Layout

- `src/cctv_cv/`: detector, tracker, runtime worker, and FastAPI app
- `web/`: static operator UI
- `runtime/`: generated events and snapshots
- `models/`: downloaded ONNX model

## Run

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e '.[dev]'
uv run uvicorn cctv_cv.main:app --host 0.0.0.0 --port 18100
```

Preferred long-running launch:

```bash
scripts/server_ctl.sh start
scripts/server_ctl.sh status
scripts/server_ctl.sh tail
```

Open:

- `http://127.0.0.1:18100/`
- `http://127.0.0.1:18100/api/health`
- `http://127.0.0.1:18100/api/status`
- `http://127.0.0.1:18100/api/events`
- `POST http://127.0.0.1:18100/api/settings`

## Runtime Notes

- Local config can live in `.env`; see `.env.example`.
- If `CCTV_SOURCE_URL` is unset, the app derives RTSP from the TP-Link env file.
- The detector uses `models/object_detection_yolox_2022nov_int8bq.onnx` by default.
- Preview FPS and inference FPS are intentionally separated. On this host the current YOLOX ONNX inference path is CPU-bound at about 0.8 FPS, but the preview stream no longer needs to stall on each inference pass.
- The MJPEG stream is rendered with boxes, track IDs, speed estimates, and trail lines.
- Segmentation can be toggled live from the frontend. When enabled, the server overlays cached object masks on the MJPEG stream and temporarily expands the visible classes to include demo objects like `chair`, `dining table`, `laptop`, `book`, and `cell phone`.
- Motion cells are drawn with simple frame differencing. Tune `CCTV_MOTION_CELL_SIZE`, `CCTV_MOTION_CELL_MIN_RATIO`, and `CCTV_MOTION_BINARY_THRESHOLD` to trade off noise, sensitivity, and cost.
- Evidence clips and image sequences are written under `runtime/evidence/`.
- The NVR web app exposes `POST /admin/system/upload_universal_file?filename=...&handler=multi_media`. The helper script [nvr_upload_file.py](/home/radxa/yuyang/dev/cctv-cv/scripts/nvr_upload_file.py:1) can use that endpoint when you provide a valid `stok` from an authenticated NVR browser session.
- For unattended use, run the service through `scripts/server_ctl.sh` so stdout/stderr are redirected to `runtime/uvicorn.log` instead of an interactive terminal. This avoids RTSP/FFmpeg log backpressure wedging the API.

## System Shape

1. Ingest: direct RTSP from the camera.
2. Detect: OpenCV DNN + YOLOX ONNX on sampled frames.
3. Track: IoU-based multi-object tracker with per-track history.
4. Store: SQLite event log plus JPEG evidence snapshots.
5. Serve: FastAPI endpoints plus a compact operator UI.

The TP-Link server API from the earlier workspace is still the right place for inventory, alert correlation, and operator metadata. This service keeps the CV path independent so it can run even when the platform preview path is unavailable.
