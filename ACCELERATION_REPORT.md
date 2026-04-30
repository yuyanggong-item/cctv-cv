# Acceleration Report

Date: 2026-04-29
Host: RK3588, Debian 12, kernel 6.1.43-20-rk2312

## What is usable

- NPU is usable for CV inference on this host.
- GPU is usable for graphics and EGL/OpenGL ES, but not currently wired into the Python inference path.
- Rockchip video blocks are usable through system GStreamer/FFmpeg packages for decode and encode offload.

## Hardware and runtime facts

- CPU: Rockchip RK3588, 8 cores.
- NPU device present as `fdab0000.npu`; current devfreq reported up to `1000000000 Hz`.
- GPU device present as `fb000000.gpu`; DRM driver is `panthor`.
- `python3-rknnlite2`, `librknnrt.so`, `gstreamer1.0-rockchip1`, `librockchip-mpp1`, and `librga2` are installed.
- `eglinfo` reports `EGL driver name: panthor` on surfaceless/device platforms.
- Project venv OpenCV 4.13.0 has `FFMPEG: YES`, `GStreamer: NO`.
- System OpenCV 4.6.0 has GStreamer support but cannot parse the current quantized OpenCV Zoo YOLOX ONNX model.

## Current project blockers

- [src/cctv_cv/yolox.py](/home/radxa/yuyang/dev/cctv-cv/src/cctv_cv/yolox.py:47) hardcodes `cv2.dnn.readNet(...)`, `DNN_BACKEND_OPENCV`, and `DNN_TARGET_CPU`.
- [src/cctv_cv/service.py](/home/radxa/yuyang/dev/cctv-cv/src/cctv_cv/service.py:258) opens RTSP with `cv2.CAP_FFMPEG`, so decode is on a generic software-oriented path.
- [src/cctv_cv/service.py](/home/radxa/yuyang/dev/cctv-cv/src/cctv_cv/service.py:279) uses CPU `cv2.resize`.
- [src/cctv_cv/service.py](/home/radxa/yuyang/dev/cctv-cv/src/cctv_cv/service.py:574) uses CPU `cv2.imencode` for MJPEG output.
- The current detector model `models/object_detection_yolox_2022nov_int8bq.onnx` imports as `opset 21` and outputs `[1, 8400, 85]`.
- RKNN Toolkit 2.3.2 rejects that model with `Unsupport onnx opset 21, need <= 19!`.

## Measured results

- Current project CPU detector path:
  - Model: `object_detection_yolox_2022nov_int8bq.onnx`
  - Runtime: project venv OpenCV 4.13.0
  - Real CCTV snapshots under `runtime/snapshots/`
  - Mean inference time: `1040.9 ms`
  - Estimated detector throughput: `0.96 FPS`

- NPU proof on the same host:
  - Reference model: Rockchip official `yolox_s.onnx` (opset 11)
  - Exported `FP` RKNN: `yolox_s_fp.rknn`
  - `RKNNLite` on-board inference, 3-core mask:
    - Mean inference time: `103.8 ms`
    - Estimated throughput: `9.64 FPS`
  - Exported `INT8` RKNN using local CCTV snapshots for calibration: `yolox_s_i8.rknn`
  - `RKNNLite` on-board inference, 3-core mask:
    - Mean inference time: `40.0 ms`
    - Estimated throughput: `25.02 FPS`

## Interpretation

- The board is absolutely worth using for CV.
- The NPU gives about a `10x` gain over the current CPU detector path even with the tested Rockchip reference YOLOX family, and about `26x` if you compare the INT8 RKNN run against the current OpenCV CPU baseline.
- The main blocker is not hardware availability. It is model and pipeline compatibility.
- The current OpenCV Zoo YOLOX model is tuned for OpenCV DNN and is not a drop-in RKNN deployment target.

## Recommended path

1. Replace the detector backend with an RKNN-backed implementation using `rknnlite.api.RKNNLite`.
2. Replace the current OpenCV Zoo YOLOX model with a Rockchip-supported model family such as YOLOX/YOLOv8/YOLOv6 in ONNX opset <= 19, then export to RKNN.
3. Keep the current tracker, motion analysis, FastAPI APIs, and frontend overlays; only swap the detector adapter first.
4. After detector migration, move RTSP decode off generic OpenCV FFmpeg into Rockchip `MPP` via GStreamer or FFmpeg `v4l2m2m`/MPP paths.
5. If evidence clip generation remains hot, move clip encoding off `cv2.VideoWriter(mp4v)` to Rockchip H.264/H.265 hardware encode.

## Risks and notes

- The host runtime library reported `librknnrt` API `2.2.0` while the exported models were built by Toolkit `2.3.2`. The models still ran, but version alignment should be cleaned up before production rollout.
- Project venv OpenCV does not expose GStreamer, so hardware video offload should not be implemented through `cv2.CAP_GSTREAMER` in the current venv without changing the Python/OpenCV packaging choice.
- The strongest first win is detector migration to RKNN. Decode/encode offload is worthwhile, but secondary compared with removing CPU YOLO inference.

## Runtime Alignment Follow-up

Checked on `2026-04-29` after the RKNN backend landed:

- Live service verification:
  - `/api/health` returned `ok: true`
  - `/api/status` reported `detector_backend: "rknn"`
  - live RKNN inference was around `33-39 ms`
- Current package/runtime mix:
  - project venv Python package: `rknn-toolkit-lite2 2.3.2`
  - host installed system package: `python3-rknnlite2 2.2.0-1`
  - host installed runtime library: `librknnrt 2.2.0`
- Runtime warning still reproduces on demand:
  - `RKNN Model version: 2.3.2 not match with rknn runtime version: 2.2.0`
- Host package sources currently offer `2.3.0-1` for both `python3-rknnlite2` and `rknpu2-rk3588`.
- A rootless process-local test that rebound the official Rockchip `librknnrt 2.3.0` into `/usr/lib/librknnrt.so` caused `Illegal instruction` before inference. That means a casual userspace-only swap is not safe on this board.

### Practical conclusion

- The NPU path is already good enough to use and should remain the default for AI work on this host.
- Exact runtime/toolkit alignment is **not solved yet**.
- The remaining safe paths are:
  1. perform a privileged full Rockchip runtime stack upgrade (`rknpu2-rk3588` plus related userspace) in a maintenance window and retest, likely with a reboot
  2. rebuild/export the RKNN model against the exact runtime line that the host supports

Until one of those is completed, keep the current RKNN backend because it is fast and functional, but treat the version warning as an unresolved production hardening item.
