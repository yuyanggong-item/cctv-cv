from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from cctv_cv.coco import COCO_CLASSES
from cctv_cv.domain import Detection
from cctv_cv.yolox import InferenceResult


def letterbox(
    src_img: np.ndarray,
    target_size: tuple[int, int],
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    src_height, src_width = src_img.shape[:2]
    ratio = min(target_size[0] / src_height, target_size[1] / src_width)
    resized_width = int(round(src_width * ratio))
    resized_height = int(round(src_height * ratio))
    resized = cv2.resize(src_img, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    delta_width = target_size[1] - resized_width
    delta_height = target_size[0] - resized_height
    left = int(round(delta_width / 2.0 - 0.1))
    right = int(round(delta_width / 2.0 + 0.1))
    top = int(round(delta_height / 2.0 - 0.1))
    bottom = int(round(delta_height / 2.0 + 0.1))
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    return padded, ratio, (left, top)


def box_process(position: np.ndarray, input_size: tuple[int, int]) -> np.ndarray:
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([input_size[1] // grid_h, input_size[0] // grid_w]).reshape(1, 2, 1, 1)

    box_xy = position[:, :2, :, :]
    box_wh = np.exp(position[:, 2:4, :, :]) * stride
    box_xy += grid
    box_xy *= stride
    box = np.concatenate((box_xy, box_wh), axis=1)

    xyxy = np.copy(box)
    xyxy[:, 0, :, :] = box[:, 0, :, :] - box[:, 2, :, :] / 2.0
    xyxy[:, 1, :, :] = box[:, 1, :, :] - box[:, 3, :, :] / 2.0
    xyxy[:, 2, :, :] = box[:, 0, :, :] + box[:, 2, :, :] / 2.0
    xyxy[:, 3, :, :] = box[:, 1, :, :] + box[:, 3, :, :] / 2.0
    return xyxy


def flatten_feature_map(feature_map: np.ndarray) -> np.ndarray:
    channels = feature_map.shape[1]
    return feature_map.transpose(0, 2, 3, 1).reshape(-1, channels)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    widths = x2 - x1
    heights = y2 - y1
    areas = widths * heights
    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        index = int(order[0])
        keep.append(index)

        xx1 = np.maximum(x1[index], x1[order[1:]])
        yy1 = np.maximum(y1[index], y1[order[1:]])
        xx2 = np.minimum(x2[index], x2[order[1:]])
        yy2 = np.minimum(y2[index], y2[order[1:]])

        inter_width = np.maximum(0.0, xx2 - xx1 + 0.00001)
        inter_height = np.maximum(0.0, yy2 - yy1 + 0.00001)
        intersection = inter_width * inter_height

        overlap = intersection / (areas[index] + areas[order[1:]] - intersection)
        remaining = np.where(overlap <= threshold)[0]
        order = order[remaining + 1]

    return np.array(keep, dtype=np.int64)


class RknnYoloXDetector:
    def __init__(
        self,
        model_path: Path,
        detect_classes: list[str],
        confidence_threshold: float,
        nms_threshold: float,
        object_threshold: float,
        core_mask: str,
        input_dtype: str,
        input_format: str,
    ) -> None:
        try:
            from rknnlite.api import RKNNLite
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "rknn-toolkit-lite2 is not installed in the active environment. "
                "Install project dependencies on the RK3588 host before using the RKNN backend."
            ) from exc

        self._rknn_lite_cls = RKNNLite
        self.model_path = str(model_path)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.object_threshold = object_threshold
        self.default_labels = set(detect_classes)
        self.input_size = (640, 640)
        self.input_dtype_name = input_dtype.strip().lower() or "uint8"
        self.input_format = input_format.strip().lower() or "nhwc"
        self.input_dtype = self._resolve_numpy_dtype(self.input_dtype_name)

        self.net = RKNNLite(verbose=False)
        load_ret = self.net.load_rknn(self.model_path)
        if load_ret != 0:
            raise RuntimeError(f"Failed to load RKNN model '{self.model_path}' (ret={load_ret}).")

        init_ret = self.net.init_runtime(core_mask=self._resolve_core_mask(core_mask))
        if init_ret != 0:
            raise RuntimeError(f"Failed to initialize RKNN runtime for '{self.model_path}' (ret={init_ret}).")

    def _resolve_core_mask(self, core_mask: str) -> int:
        mapping = {
            "auto": self._rknn_lite_cls.NPU_CORE_AUTO,
            "0": self._rknn_lite_cls.NPU_CORE_0,
            "1": self._rknn_lite_cls.NPU_CORE_1,
            "2": self._rknn_lite_cls.NPU_CORE_2,
            "0_1": self._rknn_lite_cls.NPU_CORE_0_1,
            "0_1_2": self._rknn_lite_cls.NPU_CORE_0_1_2,
        }
        normalized = core_mask.strip().lower() or "0_1_2"
        if normalized not in mapping:
            raise ValueError(
                f"Unsupported RKNN core mask '{core_mask}'. Expected one of: "
                f"{', '.join(sorted(mapping))}."
            )
        return mapping[normalized]

    def _resolve_numpy_dtype(self, input_dtype: str) -> np.dtype:
        mapping = {
            "float32": np.float32,
            "float16": np.float16,
            "uint8": np.uint8,
            "int8": np.int8,
        }
        if input_dtype not in mapping:
            raise ValueError(
                f"Unsupported RKNN input dtype '{input_dtype}'. Expected one of: "
                f"{', '.join(sorted(mapping))}."
            )
        return mapping[input_dtype]

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        padded, ratio, padding = letterbox(rgb, self.input_size)
        if self.input_format == "nchw":
            blob = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :]
        elif self.input_format == "nhwc":
            blob = padded[np.newaxis, :, :, :]
        else:
            raise ValueError(
                f"Unsupported RKNN input format '{self.input_format}'. Expected 'nhwc' or 'nchw'."
            )
        return blob.astype(self.input_dtype), ratio, padding

    def _postprocess(
        self,
        outputs: list[np.ndarray],
        ratio: float,
        padding: tuple[int, int],
        frame_shape: tuple[int, int, int],
        allowed_labels: set[str],
    ) -> list[Detection]:
        if len(outputs) != 3:
            raise RuntimeError(
                f"Expected 3 RKNN output tensors for YOLOX, got {len(outputs)} from '{self.model_path}'."
            )

        reshaped = [_output.reshape([1, -1] + list(_output.shape[-2:])) for _output in outputs]
        decoded_boxes = [flatten_feature_map(box_process(output[:, :4, :, :], self.input_size)) for output in reshaped]
        object_scores = [flatten_feature_map(output[:, 4:5, :, :]) for output in reshaped]
        class_scores = [flatten_feature_map(output[:, 5:, :, :]) for output in reshaped]

        boxes = np.concatenate(decoded_boxes, axis=0)
        object_scores_flat = np.concatenate(object_scores, axis=0).reshape(-1)
        class_scores_flat = np.concatenate(class_scores, axis=0)
        combined_scores = class_scores_flat * object_scores_flat[:, np.newaxis]

        max_scores = np.max(combined_scores, axis=1)
        class_ids = np.argmax(combined_scores, axis=1)
        score_mask = max_scores >= self.confidence_threshold
        if not np.any(score_mask):
            return []

        boxes = boxes[score_mask]
        class_ids = class_ids[score_mask]
        max_scores = max_scores[score_mask]

        left, top = padding
        height, width = frame_shape[:2]
        detections: list[Detection] = []

        for class_id in np.unique(class_ids):
            class_mask = class_ids == class_id
            class_boxes = boxes[class_mask]
            class_scores_only = max_scores[class_mask]
            keep = nms_boxes(class_boxes, class_scores_only, self.nms_threshold)

            for index in keep:
                score = float(class_scores_only[index])
                if score < self.object_threshold:
                    continue

                label = COCO_CLASSES[int(class_id)]
                if label not in allowed_labels:
                    continue

                x1, y1, x2, y2 = class_boxes[index]
                mapped_x1 = float(max(0.0, min(width, (x1 - left) / ratio)))
                mapped_y1 = float(max(0.0, min(height, (y1 - top) / ratio)))
                mapped_x2 = float(max(0.0, min(width, (x2 - left) / ratio)))
                mapped_y2 = float(max(0.0, min(height, (y2 - top) / ratio)))
                if mapped_x2 <= mapped_x1 or mapped_y2 <= mapped_y1:
                    continue

                detections.append(
                    Detection(
                        label=label,
                        score=score,
                        x1=mapped_x1,
                        y1=mapped_y1,
                        x2=mapped_x2,
                        y2=mapped_y2,
                    )
                )

        return detections

    def infer(self, frame: np.ndarray, allowed_labels: set[str] | None = None) -> InferenceResult:
        blob, ratio, padding = self._preprocess(frame)
        start = time.perf_counter()
        outputs = self.net.inference(
            inputs=[blob],
            data_type=[self.input_dtype_name],
            data_format=[self.input_format],
        )
        inference_ms = (time.perf_counter() - start) * 1000.0
        labels = allowed_labels or self.default_labels
        detections = self._postprocess(outputs, ratio, padding, frame.shape, labels)
        return InferenceResult(detections=detections, inference_ms=inference_ms)

    def close(self) -> None:
        self.net.release()

    def get_runtime_details(self) -> dict[str, object]:
        details: dict[str, object] = {
            "backend": "rknn",
            "core_mask": self._resolve_core_mask_value(),
            "input_format": self.input_format,
            "input_dtype": self.input_dtype_name,
        }
        try:
            details["sdk_version"] = self.net.get_sdk_version()
        except Exception:
            details["sdk_version"] = None
        return details

    def _resolve_core_mask_value(self) -> str:
        # Preserve the human-facing mask string used to configure RK3588 core selection.
        mapping = {
            self._rknn_lite_cls.NPU_CORE_AUTO: "auto",
            self._rknn_lite_cls.NPU_CORE_0: "0",
            self._rknn_lite_cls.NPU_CORE_1: "1",
            self._rknn_lite_cls.NPU_CORE_2: "2",
            self._rknn_lite_cls.NPU_CORE_0_1: "0_1",
            self._rknn_lite_cls.NPU_CORE_0_1_2: "0_1_2",
        }
        try:
            core_mask = self.net.rknn_runtime.core_mask
        except Exception:
            return "unknown"
        return mapping.get(core_mask, str(core_mask))
