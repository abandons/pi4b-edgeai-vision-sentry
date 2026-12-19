"""Main entry point for Pi 4B Edge AI Vision Sentry."""

import argparse
import time

from sentry.alert import AlertController
from sentry.config import AppConfig, PinConfig
from sentry.detector import MockDetector
from sentry.display import ConsoleDisplay, ILI9341Display


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pi 4B Edge AI Vision Sentry")
    parser.add_argument("--mock", action="store_true", help="Run in mock simulation mode")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Stream USB webcam (/dev/video0) live to 2.8-inch ILI9341 TFT",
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

    alert = AlertController(pins=pins, use_hardware=args.hardware)
    display = ILI9341Display(pins=pins, rotate=args.rotate)

    frame_count = 0
    fps = 0.0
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
            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if frame_count == 1 else (0.85 * fps + 0.15 * inst_fps)

            detections = []  # Phase 2: plug YOLOv8n ONNX detector here
            status = alert.update(detections, cfg.target_classes)
            display.render_frame(frame, detections, status, fps=fps)

            if frame_count % 30 == 0:
                print(f"[Live] frames={frame_count} fps={fps:.1f} state={status.state.value}")

            if args.frames > 0 and frame_count >= args.frames:
                break
    except KeyboardInterrupt:
        print("\nStopping live stream...")
    finally:
        cap.release()
        display.cleanup()
        alert.cleanup()
        print("Cleaned up camera and turned off TFT backlight.")


def main() -> None:
    args = parse_args()
    pins = PinConfig()
    cfg = AppConfig(camera_index=args.camera)

    if args.live:
        run_live(args, pins, cfg)
        return

    max_frames = args.frames if args.frames > 0 else 5
    detector = MockDetector()
    alert = AlertController(pins=pins, use_hardware=args.hardware)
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
