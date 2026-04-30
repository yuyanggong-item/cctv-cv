# CCTV CV

This repo turns the proven TP-Link CCTV setup into a local object-detection and movement-tracking service.

It follows the conclusions from `~/yuyang/test/tp-link`:

- use the direct camera RTSP feed as the primary CV source
- keep the TP-Link server API as the metadata and control path
- avoid browser HLS as the inference source

By default the app reuses `~/yuyang/test/tp-link/.env`, builds the direct RTSP URL from `TPLINK_CAMERA_*`, runs a Rockchip RKNN YOLOX detector on the RK3588 NPU, tracks detections over time, stores events in SQLite, and serves a live operator page with overlay trails.

On this RK3588, prefer hardware paths for AI and media work:

- NPU first for detector inference: `CCTV_MODEL_BACKEND=rknn`
- GPU for graphics/display workloads
- Rockchip video blocks for decode/encode work when that pipeline is wired in
- CPU only as a fallback for debugging or unsupported models

## What It Does

- reads the direct camera feed configured by `TPLINK_CAMERA_IP` / `TPLINK_CAMERA_*`
- runs object detection on sampled frames with RKNNLite on the RK3588 NPU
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
- `models/`: detector models, including the default RKNN artifact for the board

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
- The detector uses `models/yolox_s_i8.rknn` by default with `CCTV_MODEL_BACKEND=rknn`.
- If you need the old CPU path, set `CCTV_MODEL_BACKEND=opencv_dnn` and point `CCTV_MODEL_PATH` back to the ONNX model.
- On this board, CPU inference should be treated as fallback only. For AI workloads, use the RK3588 NPU whenever the model can be deployed as RKNN.
- The default `CCTV_CONFIDENCE` and `CCTV_OBJECT_THRESHOLD` are now `0.70` to suppress low-confidence junk events on the live feed.
- `CCTV_RKNN_CORE_MASK=0_1_2` uses all three RK3588 NPU cores. `CCTV_RKNN_INPUT_FORMAT` and `CCTV_RKNN_INPUT_DTYPE` are exposed because deployed RKNN models can require different runtime input layouts.
- Current verified alignment state:
  - project Python package line: `rknn-toolkit-lite2 2.3.2`
  - host system runtime line: `librknnrt 2.2.0`
  - current service works on the NPU despite the version warning
  - a rootless process-local swap to Rockchip `librknnrt 2.3.0` triggered `Illegal instruction` on this host, so do not switch runtimes casually
- Use [check_rknn_alignment.py](/home/radxa/yuyang/dev/cctv-cv/scripts/check_rknn_alignment.py:1) to print the current RKNN package/runtime state and a live inference probe.
- Preview FPS and inference FPS are intentionally separated. On this host the RKNN detector path is substantially faster than the old OpenCV CPU path, so the preview stream no longer needs to stall on each inference pass.
- The MJPEG stream is rendered with boxes, track IDs, speed estimates, and trail lines.
- Segmentation can be toggled live from the frontend. When enabled, the server overlays cached object masks on the MJPEG stream and temporarily expands the visible classes to include demo objects like `chair`, `dining table`, `laptop`, `book`, and `cell phone`.
- Motion cells are drawn with simple frame differencing. Tune `CCTV_MOTION_CELL_SIZE`, `CCTV_MOTION_CELL_MIN_RATIO`, and `CCTV_MOTION_BINARY_THRESHOLD` to trade off noise, sensitivity, and cost.
- Evidence clips and image sequences are written under `runtime/evidence/`.
- Local retention is enforced:
  - `CCTV_EVIDENCE_MAX_DIRS`
  - `CCTV_EVIDENCE_MAX_TOTAL_MB`
  - `CCTV_SNAPSHOT_MAX_FILES`
  - `CCTV_EVENTS_MAX_ROWS`
- The TP-Link NVR flow is now partially diagnosed and working:
  - login works on `http://<TPLINK_NVR_IP>/` with `{"method":"do","login":{"username":"<CCTV_NVR_USERNAME or TPLINK_LOCAL_USERNAME>","password":"<orgAuthPwd>"}}`
  - media upload works on `POST /stok=<stok>/admin/system/upload_universal_file?filename=...&handler=multi_media`
  - uploaded files are served from `http://<TPLINK_NVR_IP>/web-static/multimedia_files/<filename>`
  - remote delete works on `POST /stok=<stok>/ds` with `multimedia_upload.remove_multi_media_file`
- The helper script [nvr_upload_file.py](/home/radxa/yuyang/dev/cctv-cv/scripts/nvr_upload_file.py:1) can now authenticate with username/password directly; manual `stok` is optional.
- When NVR upload succeeds and `CCTV_DELETE_LOCAL_AFTER_NVR_UPLOAD=true`, the service can drop the local per-track evidence folder after switching event metadata to the NVR-hosted URLs.
- For unattended use, run the service through `scripts/server_ctl.sh` so stdout/stderr are redirected to `runtime/uvicorn.log` instead of an interactive terminal. This avoids RTSP/FFmpeg log backpressure wedging the API.

## System Shape

1. Ingest: direct RTSP from the camera.
2. Detect: RKNNLite + YOLOX RKNN on sampled frames.
3. Track: IoU-based multi-object tracker with per-track history.
4. Store: SQLite event log plus JPEG evidence snapshots.
5. Serve: FastAPI endpoints plus a compact operator UI.

The TP-Link server API from the earlier workspace is still the right place for inventory, alert correlation, and operator metadata. This service keeps the CV path independent so it can run even when the platform preview path is unavailable.
