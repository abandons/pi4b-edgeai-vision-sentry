"""Edge AI object detection abstraction, MockDetector, and YOLOv8 ONNX Runtime detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Protocol


COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


@dataclass(frozen=True)
class Detection:
    """Single bounding-box detection result."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


class Detector(Protocol):
    """Protocol for vision detectors."""

    def detect(self, frame) -> list[Detection]:
        """Run inference on a single image frame."""
        ...


class MockDetector:
    """Deterministic detector for testing state transitions without camera/model."""

    def __init__(self) -> None:
        self._step = 0

    def detect(self, frame) -> list[Detection]:
        self._step += 1
        # Alternate between empty scene and person detection
        if self._step % 2 == 0:
            return [Detection(label="person", confidence=0.89, bbox=(60, 40, 180, 280))]
        return []


def _nms_numpy(boxes, scores, iou_threshold: float) -> list[int]:
    """Pure-NumPy Non-Maximum Suppression returning kept indices."""
    import numpy as np

    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_threshold]
    return keep


def decode_yolov8_output(
    raw_output,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[int, int],
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
    class_names: tuple[str, ...] = COCO_CLASSES,
) -> list[Detection]:
    """Decode raw YOLOv8 ONNX output tensor into original-image Detection objects."""
    import numpy as np

    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        return []

    # Standard YOLOv8 ONNX shape is (4 + num_classes, num_anchors); transpose to (num_anchors, 4 + num_classes)
    expected_channels = 4 + len(class_names)
    if preds.shape[0] == expected_channels and preds.shape[1] != expected_channels:
        preds = preds.T
    elif preds.shape[0] < preds.shape[1] and preds.shape[1] != expected_channels:
        preds = preds.T

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    if class_scores.size == 0:
        return []

    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_ids)), class_ids]

    mask = confidences >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    # Convert center (cx, cy, w, h) to corner (x1, y1, x2, y2) in letterboxed space
    half_w = boxes_xywh[:, 2] / 2.0
    half_h = boxes_xywh[:, 3] / 2.0
    x1 = (boxes_xywh[:, 0] - half_w - pad[0]) / scale
    y1 = (boxes_xywh[:, 1] - half_h - pad[1]) / scale
    x2 = (boxes_xywh[:, 0] + half_w - pad[0]) / scale
    y2 = (boxes_xywh[:, 1] + half_h - pad[1]) / scale

    orig_h, orig_w = orig_shape
    x1 = np.clip(x1, 0, orig_w - 1)
    y1 = np.clip(y1, 0, orig_h - 1)
    x2 = np.clip(x2, 0, orig_w - 1)
    y2 = np.clip(y2, 0, orig_h - 1)

    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
    keep = _nms_numpy(boxes_xyxy, confidences, iou_threshold)

    results: list[Detection] = []
    for idx in keep:
        cid = int(class_ids[idx])
        label = class_names[cid] if cid < len(class_names) else f"class_{cid}"
        bx = boxes_xyxy[idx]
        results.append(
            Detection(
                label=label,
                confidence=float(confidences[idx]),
                bbox=(int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])),
            )
        )
    return results


class YOLOv8OnnxDetector:
    """Lightweight YOLOv8 ONNX Runtime detector optimized for Raspberry Pi 4B CPU."""

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        num_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        model_file = Path(model_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_file}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(model_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape  # [batch, channels, height, width]
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 640
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 640
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def _preprocess(self, bgr_frame) -> tuple[object, float, tuple[int, int]]:
        import cv2
        import numpy as np

        orig_h, orig_w = bgr_frame.shape[:2]
        scale = min(self.input_w / orig_w, self.input_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        resized = cv2.resize(bgr_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.input_w - new_w) // 2
        pad_y = (self.input_h - new_h) // 2

        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # NCHW
        return blob, scale, (pad_x, pad_y)

    def detect(self, frame) -> list[Detection]:
        blob, scale, pad = self._preprocess(frame)
        outputs = self._session.run(None, {self._input_name: blob})
        return decode_yolov8_output(
            raw_output=outputs[0],
            orig_shape=frame.shape[:2],
            scale=scale,
            pad=pad,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )


class AsyncDetector:
    """Runs object detection on a background thread with single-slot frame dropping.

    Keeps the main display loop smooth by never blocking on inference and always
    processing the most recently submitted frame rather than queuing stale ones.
    """

    def __init__(self, detector: Detector) -> None:
        self._detector = detector
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_frame: object | None = None
        self._has_pending = False
        self._latest_detections: list[Detection] = []
        self._latest_infer_ms: float = 0.0
        self._infer_count: int = 0
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        """Return True while the background inference worker is alive."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the background inference worker thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="sentry-async-detector",
            daemon=True,
        )
        self._thread.start()

    def submit(self, frame: object) -> None:
        """Submit the latest frame for inference, overwriting any unconsumed frame."""
        frame_copy = frame.copy() if hasattr(frame, "copy") else frame
        with self._lock:
            self._pending_frame = frame_copy
            self._has_pending = True
        self._frame_event.set()

    def get_latest(self) -> tuple[list[Detection], float, int]:
        """Return (detections, infer_ms, infer_count) without blocking."""
        with self._lock:
            return list(self._latest_detections), self._latest_infer_ms, self._infer_count

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the worker thread to exit and wait for completion."""
        self._stop_event.set()
        self._frame_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            self._frame_event.wait()
            if self._stop_event.is_set():
                break

            with self._lock:
                self._frame_event.clear()
                if not self._has_pending:
                    continue
                frame = self._pending_frame
                self._pending_frame = None
                self._has_pending = False

            t0 = time.perf_counter()
            detections = self._detector.detect(frame)
            infer_ms = (time.perf_counter() - t0) * 1000.0

            with self._lock:
                self._latest_detections = detections
                self._latest_infer_ms = infer_ms
                self._infer_count += 1
