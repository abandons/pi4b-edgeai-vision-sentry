"""Main entry point for Pi 4B Edge AI Vision Sentry."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from sentry.alert import AlertController
from sentry.config import AppConfig, PinConfig
from sentry.detector import AsyncDetector, Detection, MockDetector, YOLOv8OnnxDetector
from sentry.display import ConsoleDisplay, ILI9341Display


def read_cpu_temp_c() -> float | None:
    """Read Raspberry Pi SoC temperature in Celsius if available."""
    thermal = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return int(thermal.read_text().strip()) / 1000.0
    except OSError:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pi 4B Edge AI Vision Sentry")
    parser.add_argument("--mock", action="store_true", help="Run in mock simulation mode")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Stream USB webcam (/dev/video0) live to 2.8-inch ILI9341 TFT",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Path to YOLOv8 ONNX model (e.g. models/yolov8n.onnx). Omit for camera-only preview.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="Detection confidence threshold (default: 0.45)",
    )
    parser.add_argument(
        "--alert-hold",
        type=float,
        default=1.5,
        help="Seconds to hold ALERT/MUTED after target leaves frame (default: 1.5)",
    )
    parser.add_argument(
        "--targets",
        type=str,
        default="person",
        help="Comma-separated alert target COCO classes (default: person)",
    )
    parser.add_argument(
        "--infer-every",
        type=int,
        default=1,
        help="Run/submit AI inference every N frames (default: 1)",
    )
    parser.add_argument(
        "--sync-infer",
        action="store_true",
        help="Run AI inference synchronously on the main loop instead of background thread",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=0,
        help="Max frames to process (0 = unlimited in --live, defaults to 5 in --mock)",
    )
    parser.add_argument("--hardware", action="store_true", help="Enable LED/Buzzer GPIO outputs")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument(
        "--rotate",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="TFT rotation (0=0°, 1=90°, 2=180°, 3=270°)",
    )
    return parser.parse_args()


def run_live(args: argparse.Namespace, pins: PinConfig, cfg: AppConfig) -> None:
    import cv2

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera index {args.camera} (/dev/video{args.camera})")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    detector: YOLOv8OnnxDetector | None = None
    async_detector: AsyncDetector | None = None
    if args.model:
        detector = YOLOv8OnnxDetector(
            model_path=args.model,
            conf_threshold=cfg.confidence_threshold,
        )
        mode_str = "sync" if args.sync_infer else "async-thread"
        print(
            f"Loaded ONNX model: {args.model} "
            f"(input={detector.input_w}x{detector.input_h}, conf>={cfg.confidence_threshold:.2f}, "
            f"targets={cfg.target_classes}, infer={mode_str})"
        )
        if not args.sync_infer:
            async_detector = AsyncDetector(detector)
            async_detector.start()

    alert = AlertController(
        pins=pins,
        use_hardware=args.hardware,
        alert_hold_seconds=cfg.alert_hold_seconds,
    )
    display = ILI9341Display(pins=pins, rotate=args.rotate)

    frame_count = 0
    fps = 0.0
    infer_ms = 0.0
    last_detections: list[Detection] = []
    infer_every = max(1, args.infer_every)
    t_prev = time.perf_counter()

    print(
        f"Live camera -> ILI9341 TFT started "
        f"({cfg.frame_width}x{cfg.frame_height}, rotate={args.rotate}). Press Ctrl+C to stop."
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            frame_count += 1
            if async_detector is not None:
                if frame_count == 1 or frame_count % infer_every == 0:
                    async_detector.submit(frame)
                last_detections, infer_ms, _ = async_detector.get_latest()
            elif detector is not None and (frame_count == 1 or frame_count % infer_every == 0):
                t0 = time.perf_counter()
                last_detections = detector.detect(frame)
                infer_ms = (time.perf_counter() - t0) * 1000.0

            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if frame_count == 1 else (0.85 * fps + 0.15 * inst_fps)

            status = alert.update(last_detections, cfg.target_classes)
            display.render_frame(
                frame,
                last_detections,
                status,
                fps=fps,
                infer_ms=infer_ms,
                target_classes=cfg.target_classes,
            )

            if frame_count % 30 == 0:
                temp = read_cpu_temp_c()
                temp_str = f" temp={temp:.1f}C" if temp is not None else ""
                det_str = ", ".join(f"{d.label}:{d.confidence:.2f}" for d in last_detections) or "none"
                print(
                    f"[Live] frames={frame_count} fps={fps:.1f} infer={infer_ms:.0f}ms"
                    f"{temp_str} state={status.state.value} det=[{det_str}]"
                )

            if args.frames > 0 and frame_count >= args.frames:
                break
    except KeyboardInterrupt:
        print("\nStopping live stream...")
    finally:
        if async_detector is not None:
            async_detector.stop()
        cap.release()
        display.cleanup()
        alert.cleanup()
        print("Cleaned up camera and turned off TFT backlight.")


def main() -> None:
    args = parse_args()
    pins = PinConfig()
    targets = tuple(t.strip() for t in args.targets.split(",") if t.strip())
    cfg = AppConfig(
        camera_index=args.camera,
        confidence_threshold=args.conf,
        target_classes=targets or ("person",),
        model_path=args.model or AppConfig.model_path,
        alert_hold_seconds=max(0.0, args.alert_hold),
    )

    if args.live:
        run_live(args, pins, cfg)
        return

    max_frames = args.frames if args.frames > 0 else 5
    detector = MockDetector()
    alert = AlertController(
        pins=pins,
        use_hardware=args.hardware,
        alert_hold_seconds=cfg.alert_hold_seconds,
    )
    display = ConsoleDisplay(pins=pins)

    try:
        for idx in range(1, max_frames + 1):
            detections = detector.detect(frame=None)
            status = alert.update(detections, cfg.target_classes)
            display.render(idx, detections, status)
            time.sleep(0.05)
    finally:
        display.cleanup()
        alert.cleanup()


if __name__ == "__main__":
    main()
