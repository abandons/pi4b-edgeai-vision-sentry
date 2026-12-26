"""Hardware pinout and runtime configuration for Pi 4B Edge AI Vision Sentry."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PinConfig:
    """BCM GPIO pin assignments matching 01-Architecture-and-Work-Plan.md."""

    # Status LEDs (connect via 220-330 ohm resistor)
    led_green: int = 17
    led_red: int = 27

    # Active buzzer module (low-level trigger: LOW = sound on; GPIO 6 defaults to pull-up at boot)
    buzzer: int = 6
    buzzer_active_low: bool = True

    # Tactile push button (internal pull-up enabled, pressed = LOW)
    button_mode: int = 5

    # 2.8" ILI9341 SPI TFT LCD (SPI0 CE0)
    tft_dc: int = 24
    tft_rst: int = 25
    tft_cs: int = 8
    tft_backlight: int = 18
    tft_width: int = 320
    tft_height: int = 240
    tft_rotate: int = 0
    tft_bus_speed_hz: int = 32_000_000


@dataclass(frozen=True)
class AppConfig:
    """Inference and alert thresholds."""

    camera_index: int = 0
    frame_width: int = 320
    frame_height: int = 240
    confidence_threshold: float = 0.45
    target_classes: tuple[str, ...] = ("person",)
    model_path: str = "models/yolov8n_320.onnx"
    alert_hold_seconds: float = 1.5
