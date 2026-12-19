"""Alert state machine and LED/Buzzer hardware controller."""

from dataclasses import dataclass
from enum import Enum

from sentry.config import PinConfig
from sentry.detector import Detection


class SentryState(str, Enum):
    """Operating state of the sentry unit."""

    SAFE = "SAFE"
    ALERT = "ALERT"
    MUTED = "MUTED"


@dataclass(frozen=True)
class AlertStatus:
    """Snapshot of current output state."""

    state: SentryState
    green_led: bool
    red_led: bool
    buzzer_on: bool
    muted: bool


class AlertController:
    """Controls Green/Red LEDs and active buzzer with automatic mock fallback."""

    def __init__(self, pins: PinConfig, use_hardware: bool = False) -> None:
        self.pins = pins
        self.muted = False
        self._hw_ready = False
        self._green = None
        self._red = None
        self._buzzer = None

        if use_hardware:
            self._init_gpio()

    def _init_gpio(self) -> None:
        from gpiozero import LED, OutputDevice

        self._green = LED(self.pins.led_green)
        self._red = LED(self.pins.led_red)
        self._buzzer = OutputDevice(
            self.pins.buzzer,
            active_high=not self.pins.buzzer_active_low,
            initial_value=False,
        )
        self._hw_ready = True

    def toggle_mute(self) -> bool:
        """Toggle buzzer mute state and return the new mute flag."""
        self.muted = not self.muted
        return self.muted

    def update(self, detections: list[Detection], target_classes: tuple[str, ...]) -> AlertStatus:
        """Update LED and buzzer outputs based on detections."""
        triggered = any(d.label in target_classes for d in detections)

        if not triggered:
            state = SentryState.SAFE
            green_on, red_on, buzzer_on = True, False, False
        elif self.muted:
            state = SentryState.MUTED
            green_on, red_on, buzzer_on = False, True, False
        else:
            state = SentryState.ALERT
            green_on, red_on, buzzer_on = False, True, True

        if self._hw_ready:
            self._apply_gpio(green_on, red_on, buzzer_on)

        return AlertStatus(
            state=state,
            green_led=green_on,
            red_led=red_on,
            buzzer_on=buzzer_on,
            muted=self.muted,
        )

    def _apply_gpio(self, green_on: bool, red_on: bool, buzzer_on: bool) -> None:
        self._green.on() if green_on else self._green.off()
        self._red.on() if red_on else self._red.off()
        self._buzzer.on() if buzzer_on else self._buzzer.off()

    def cleanup(self) -> None:
        """Turn off outputs safely on exit."""
        if self._hw_ready:
            self._apply_gpio(False, False, False)
