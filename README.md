# Pi 4B Edge AI Vision Sentry

A compact Raspberry Pi 4B Edge AI computer-vision sentry featuring real-time object detection, a 2.8-inch SPI ILI9341 TFT LCD live feed, dual-color LED status indicators, and an active buzzer alarm.

## Target Competitions
- **Hackster.io — Junk Drawer Competition** (*Light It Up*, closes 2027-01-10)
- **PCBWay & Tindie — AI Hardware Creative Challenge 2026** (closes 2027-01-31)
- **Instructables — Anything Goes Contest** (closes 2027-02-01)

## Hardware Summary
- **Compute**: Raspberry Pi 4 Model B
- **Camera**: 1080P USB UVC Webcam (M-JPEG, `/dev/video0`)
- **Display**: 2.8-inch SPI TFT LCD (`ILI9341`, `320x240`, GPIO18 backlight control)
- **Indicators & Input**: Green/Red 5mm LEDs (with resistors), Active Buzzer (low-level trigger), Tactile Push Button
- **Optional Sensors**: `BME280` (I2C), `MPU-6050` (I2C), `INMP441` (I2S)

## Project Structure
```text
pi4b-edgeai-vision-sentry/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── sentry/
│       ├── __init__.py
│       ├── config.py       # GPIO pinout & inference thresholds
│       ├── detector.py     # ONNX Runtime / Mock Edge AI detector
│       ├── alert.py        # State machine & LED/Buzzer controller
│       ├── display.py      # ILI9341 SPI TFT & Mock preview driver
│       └── main.py         # Main runtime loop
└── tests/
    └── test_state_machine.py
```

## Quick Start (Phase 0 Mock Mode)
Run unit tests without hardware attached:
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Run main pipeline in mock simulation mode:
```bash
PYTHONPATH=src python3 -m sentry.main --mock --frames 5
```
