# Pi 4B Edge AI Vision Sentry

A compact Raspberry Pi 4B Edge AI computer-vision sentry featuring real-time object detection, a 2.8-inch SPI ILI9341 TFT LCD live feed, dual-color LED status indicators, an active buzzer alarm, and a tactile mute button.

- **Demo Video**: [YouTube (2-min narrated demo)](https://youtu.be/mXpo6vGHkv4)
- **Wiring Schematic**: [wiring-diagram-cirkit.pdf](docs/wiring-diagram-cirkit.pdf) | [wiring-diagram-cirkit.png](docs/images/wiring-diagram-cirkit.png)
- **Custom Pi HAT PCB (KiCad 10 + Gerbers)**: [hardware/sentry-hat/](hardware/sentry-hat/) | [sentry-hat-gerbers.zip](hardware/sentry-hat/sentry-hat-gerbers.zip) | [3D Render](docs/images/sentry-hat-3d.png)

## Target Competitions
- **Hackster.io — Junk Drawer Competition** (*Light It Up*, closes 2027-01-10)
- **PCBWay 9th Project Design Contest** (`Edge AI & IoT`, closes 2027-01-24)
- **PCBWay & Tindie — AI Hardware Creative Challenge 2026** (closes 2027-01-31)
- **Instructables — Anything Goes Contest** (closes 2027-02-01)

## Hardware & Pinout Summary

| Component | Interface / BCM Pin | Notes |
| :--- | :--- | :--- |
| **Compute** | Raspberry Pi 4 Model B | Raspberry Pi OS Lite (64-bit) |
| **USB Camera** | `/dev/video0` (UVC M-JPEG) | 1080P USB Webcam (`320x240` capture for TFT) |
| **2.8" TFT LCD (`ILI9341`)** | `SPI0 CE0` (`DC=GPIO24`, `RST=GPIO25`, `CS=GPIO8`, `BL=GPIO18`) | `320x240`, 32 MHz SPI, backlight off by default |
| **Green LED (SAFE)** | `GPIO 17` (Pin 11) | Connect via 220–330 Ω resistor |
| **Red LED (ALERT / MUTED)** | `GPIO 27` (Pin 13) | Connect via 220–330 Ω resistor |
| **Active Buzzer** | `GPIO 6` (Pin 31) | Low-level trigger (`LOW` = sound on, hardware pull-up at boot) |
| **Mute Button** | `GPIO 5` (Pin 29) | Internal pull-up (`LOW` on press, `bounce_time=0.2s`), toggles buzzer mute |
| **Optional Sensors** | `BME280` / `MPU-6050` (`I2C1`), `INMP441` (`I2S`) | Shared expansion sensors |

## Project Structure
```text
pi4b-edgeai-vision-sentry/
├── README.md
├── requirements.txt
├── requirements-pi.txt
├── requirements-test.txt
├── .gitignore
├── src/
│   └── sentry/
│       ├── __init__.py
│       ├── config.py       # GPIO pinout & inference thresholds
│       ├── detector.py     # ONNX Runtime, AsyncDetector thread, & MockDetector
│       ├── alert.py        # Thread-safe state machine, LED/Buzzer & GPIO5 button
│       ├── display.py      # ILI9341 SPI TFT & Console display driver
│       └── main.py         # Main runtime loop (--mock / --live / --hardware)
└── tests/
    ├── test_async_detector.py
    ├── test_detector.py
    └── test_state_machine.py
```

## Development & Verification Workflow

### 0. Environment Setup
- **Minimal unit-test environment (Mac / Linux)**:
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r requirements-test.txt
  ```
- **Full inference / Linux workstation**:
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  ```
- **Raspberry Pi 4B (OS Lite 64-bit, includes GPIO & SPI TFT drivers)**:
  ```bash
  sudo apt update && sudo apt install -y python3-venv python3-pip swig liblgpio-dev v4l-utils i2c-tools
  python3 -m venv ~/hwtest
  ~/hwtest/bin/pip install -r requirements-pi.txt
  ```

### 1. Run Unit Tests (Mac / Linux / Pi — No Hardware Required)
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
- `test_state_machine.py`: Verifies `SAFE` / `ALERT` / `MUTED` transitions, `GPIO 5` button binding, and cleanup.
- `test_async_detector.py`: Verifies non-blocking background inference and single-slot stale frame dropping.
- `test_detector.py`: Verifies YOLOv8 ONNX output decoding & letterbox unscaling (runs when `numpy` is installed).

### 2. Mock Simulation Mode (No Camera / TFT Required)
```bash
PYTHONPATH=src python3 -m sentry.main --mock --frames 5
```

### 3. Live Camera Preview Only (Pi 4B + USB Webcam + ILI9341 TFT)
```bash
PYTHONPATH=src python3 -m sentry.main --live --rotate 0
```

### 4. Live Edge AI Sentry + Hardware GPIO (Default Async Inference Thread)
Runs YOLOv8n ONNX inference on a background thread (`AsyncDetector`) so the TFT display loop stays smooth while detection runs concurrently. Press the `GPIO 5` button at any time to toggle `MUTED` mode (silences buzzer while keeping red LED and TFT `MUTED` banner active; automatically resets to unmuted when returning to `SAFE`):
```bash
PYTHONPATH=src python3 -m sentry.main --live --hardware --model models/yolov8n_320.onnx --conf 0.35 --targets person --alert-hold 1.5
```

### 5. Synchronous Baseline Benchmark (Optional Comparison)
Use `--sync-infer` to run inference synchronously on the main loop for before/after FPS comparison:
```bash
PYTHONPATH=src python3 -m sentry.main --live --sync-infer --model models/yolov8n.onnx --infer-every 2 --frames 60
```

## Edge AI Benchmark: `640×640` vs `320×320` on Raspberry Pi 4B

Measured on `Raspberry Pi 4 Model B` (Raspberry Pi OS Lite 64-bit, `CPUExecutionProvider`, `num_threads=4`, `5` warmup + `30` timed runs, `throttled=0x0`, Peak RSS `156.8 MB`):

```bash
PYTHONPATH=src ~/hwtest/bin/python scripts/benchmark_onnx.py --warmup 5 --runs 30
```

| Model | Input Size | Load (ms) | Mean (ms) | P95 (ms) | Min / Max (ms) | Throughput (FPS) | SoC Temp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolov8n.onnx` | 640×640 | 1034.4 | 486.6 | 499.1 | 478.0 / 509.3 | 2.06 | 25.3°C → 38.9°C |
| `yolov8n_320.onnx` | 320×320 | 351.2 | **118.7** | 120.1 | 117.9 / 120.2 | **8.43** | 38.9°C → 39.9°C |

Switching to `320×320` delivers a **4.10× inference speedup** (and 2.95× faster model load), making real-time Edge AI detection practical on Pi 4B CPU alongside `AsyncDetector` background threading.

## Custom KiCad Pi HAT (`hardware/sentry-hat/`)

![Pi 4B Vision Sentry HAT 3D Render](docs/images/sentry-hat-3d.png)

A 2-layer 65×56 mm Raspberry Pi HAT (`KiCad 10`, **0 DRC errors**, **0 unconnected pads**) consolidating the breadboard prototype onto a solderable board:
- **`J1`**: 40-pin Raspberry Pi GPIO socket + 4× M2.5 mounting holes (`MH1–MH4`)
- **`J2`**: 14-pin `ILI9341` SPI TFT socket (`SKU SPI2802`, `SPI0 CE0` + `BL=GPIO18` + touch pins)
- **`D1/R1`, `D2/R2`**: Green (`GPIO17`) & Red (`GPIO27`) status LEDs with `330 Ω` resistors
- **`J3`**: 3-pin active buzzer header (`3.3V`, `GND`, `GPIO6`)
- **`SW1`**: 6 mm tactile mute/mode button (`GPIO5` ↔ `GND`)
- **`J4`**: 4-pin `I2C1` expansion header (`3.3V`, `GND`, `SCL`, `SDA`)
- **Manufacturing files**: [sentry-hat-gerbers.zip](hardware/sentry-hat/sentry-hat-gerbers.zip) (Gerbers + Excellon drill)
