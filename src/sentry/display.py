"""Display driver abstraction for 2.8-inch ILI9341 SPI TFT and mock console."""

from __future__ import annotations

from sentry.alert import AlertStatus, SentryState
from sentry.config import PinConfig
from sentry.detector import Detection


class ConsoleDisplay:
    """Lightweight console display for Phase 0 verification without physical TFT."""

    def __init__(self, pins: PinConfig) -> None:
        self.pins = pins

    def render(self, frame_idx: int, detections: list[Detection], status: AlertStatus) -> None:
        targets = ", ".join(f"{d.label}({d.confidence:.2f})" for d in detections) or "none"
        print(
            f"[Frame {frame_idx:03d}] state={status.state.value:<5} "
            f"green={int(status.green_led)} red={int(status.red_led)} "
            f"buzzer={int(status.buzzer_on)} detections=[{targets}]"
        )

    def cleanup(self) -> None:
        """No-op cleanup for console display."""


class ILI9341Display:
    """2.8-inch ILI9341 SPI TFT display driver with GPIO backlight control."""

    def __init__(self, pins: PinConfig, rotate: int | None = None) -> None:
        import RPi.GPIO as GPIO
        from luma.core.interface.serial import spi
        from luma.lcd.device import ili9341

        self.pins = pins
        self._gpio = GPIO
        self._rotate = pins.tft_rotate if rotate is None else rotate

        serial = spi(
            port=0,
            device=0,
            gpio_DC=pins.tft_dc,
            gpio_RST=pins.tft_rst,
            bus_speed_hz=pins.tft_bus_speed_hz,
        )
        self._device = ili9341(
            serial,
            width=pins.tft_width,
            height=pins.tft_height,
            rotate=self._rotate,
        )

        # Configure backlight pin (GPIO18 / Pin 12) and turn on
        self._gpio.setwarnings(False)
        self._gpio.setmode(self._gpio.BCM)
        self._gpio.setup(pins.tft_backlight, self._gpio.OUT)
        self.set_backlight(True)

    def set_backlight(self, enabled: bool) -> None:
        """Turn TFT backlight on or off via GPIO."""
        self._gpio.output(
            self.pins.tft_backlight,
            self._gpio.HIGH if enabled else self._gpio.LOW,
        )

    def render_frame(
        self,
        bgr_frame,
        detections: list[Detection],
        status: AlertStatus,
        fps: float = 0.0,
        infer_ms: float = 0.0,
        target_classes: tuple[str, ...] = ("person",),
    ) -> None:
        """Draw detections and HUD onto a BGR OpenCV frame and push to TFT."""
        import cv2
        from PIL import Image, ImageDraw

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        if img.size != (self._device.width, self._device.height):
            img = img.resize((self._device.width, self._device.height), Image.BILINEAR)

        draw = ImageDraw.Draw(img)

        # Draw bounding boxes (red for alert targets, cyan-green for other COCO objects)
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            is_target = det.label in target_classes
            color = (255, 60, 60) if is_target else (60, 220, 160)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            label_y = max(20, y1 - 12)
            draw.text((x1 + 3, label_y), f"{det.label} {det.confidence:.2f}", fill=color)

        # Top HUD bar
        bar_color = {
            SentryState.SAFE: (20, 110, 50),
            SentryState.ALERT: (180, 30, 30),
            SentryState.MUTED: (160, 110, 20),
        }[status.state]
        draw.rectangle([0, 0, self._device.width, 18], fill=bar_color)
        if infer_ms > 0:
            hud_text = (
                f" {status.state.value} | {fps:4.1f}FPS | {infer_ms:4.0f}ms | DET:{len(detections)}"
            )
        else:
            hud_text = f" {status.state.value} | FPS:{fps:4.1f} | DET:{len(detections)}"
        draw.text((4, 4), hud_text, fill=(255, 255, 255))

        self._device.display(img)

    def cleanup(self) -> None:
        """Clear screen and turn off backlight on exit."""
        from PIL import Image

        try:
            black = Image.new("RGB", (self._device.width, self._device.height), "black")
            self._device.display(black)
        finally:
            self.set_backlight(False)
            self._device.cleanup()
