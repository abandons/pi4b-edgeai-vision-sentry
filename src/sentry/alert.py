"""Alert state machine and LED/Buzzer hardware controller."""

from dataclasses import dataclass
from enum import Enum
import threading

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
    """Controls Green/Red LEDs, active buzzer, and mute button with mock fallback."""

    def __init__(self, pins: PinConfig, use_hardware: bool = False) -> None:
        self.pins = pins
        self.muted = False
        self._hw_ready = False
        self._lock = threading.Lock()
        self._green = None
        self._red = None
        self._buzzer = None
        self._button = None

        if use_hardware:
            self._init_gpio()

    def _init_gpio(self) -> None:
        from gpiozero import Button, LED, OutputDevice

        self._green = LED(self.pins.led_green)
        self._red = LED(self.pins.led_red)
        self._buzzer = OutputDevice(
            self.pins.buzzer,
            active_high=not self.pins.buzzer_active_low,
            initial_value=False,
        )
        self._button = Button(
            self.pins.button_mode,
            pull_up=True,
            bounce_time=0.2,
        )
        self._button.when_pressed = self._on_button_pressed
        self._hw_ready = True

    def _on_button_pressed(self) -> None:
        """Handle hardware mute button press from gpiozero callback thread."""
        with self._lock:
            self.muted = not self.muted
            if self._hw_ready and self.muted and self._buzzer is not None:
                self._buzzer.off()

    def toggle_mute(self) -> bool:
        """Toggle buzzer mute state and return the new mute flag."""
        with self._lock:
            self.muted = not self.muted
            if self._hw_ready and self.muted and self._buzzer is not None:
                self._buzzer.off()
            return self.muted

    def update(self, detections: list[Detection], target_classes: tuple[str, ...]) -> AlertStatus:
        """Update LED and buzzer outputs based on detections."""
        triggered = any(d.label in target_classes for d in detections)

        with self._lock:
            muted = self.muted
            if not triggered:
                state = SentryState.SAFE
                green_on, red_on, buzzer_on = True, False, False
            elif muted:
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
            muted=muted,
        )

    def _apply_gpio(self, green_on: bool, red_on: bool, buzzer_on: bool) -> None:
        self._green.on() if green_on else self._green.off()
        self._red.on() if red_on else self._red.off()
        self._buzzer.on() if buzzer_on else self._buzzer.off()

    def cleanup(self) -> None:
        """Turn off outputs and release GPIO resources safely on exit."""
        with self._lock:
            if self._hw_ready:
                self._apply_gpio(False, False, False)
            if self._button is not None:
                self._button.close()
                self._button = None
