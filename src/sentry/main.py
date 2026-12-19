"""Main entry point for Pi 4B Edge AI Vision Sentry."""

import argparse
import time

from sentry.alert import AlertController
from sentry.config import AppConfig, PinConfig
from sentry.detector import MockDetector
from sentry.display import ConsoleDisplay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pi 4B Edge AI Vision Sentry")
    parser.add_argument("--mock", action="store_true", help="Run in mock simulation mode")
    parser.add_argument("--frames", type=int, default=5, help="Max frames in mock mode")
    parser.add_argument("--hardware", action="store_true", help="Enable Raspberry Pi GPIO outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pins = PinConfig()
    cfg = AppConfig()

    detector = MockDetector() if args.mock else MockDetector()
    alert = AlertController(pins=pins, use_hardware=args.hardware)
    display = ConsoleDisplay(pins=pins)

    try:
        for idx in range(1, args.frames + 1):
            detections = detector.detect(frame=None)
            status = alert.update(detections, cfg.target_classes)
            display.render(idx, detections, status)
            time.sleep(0.05)
    finally:
        alert.cleanup()


if __name__ == "__main__":
    main()
