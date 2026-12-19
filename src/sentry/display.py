"""Display driver abstraction for 2.8-inch ST7789 SPI TFT and mock console."""

from sentry.alert import AlertStatus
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
