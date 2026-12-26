"""Benchmark YOLOv8n ONNX 640x640 vs 320x320 inference on Raspberry Pi 4B."""

from __future__ import annotations

import argparse
from pathlib import Path
import resource
import statistics
import subprocess
import time

import numpy as np

from sentry.detector import YOLOv8OnnxDetector


def read_soc_temp() -> str:
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True).strip()
        return out.replace("temp=", "")
    except Exception:
        return "N/A"


def read_throttled() -> str:
    try:
        return subprocess.check_output(["vcgencmd", "get_throttled"], text=True).strip()
    except Exception:
        return "N/A"


def capture_test_frame(width: int = 320, height: int = 240):
    try:
        import cv2

        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                return frame, "USB UVC /dev/video0"
    except Exception:
        pass
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8), "synthetic"


def bench_model(model_path: Path, frame, warmup: int, runs: int, threads: int) -> dict[str, object]:
    temp_before = read_soc_temp()
    t0 = time.perf_counter()
    detector = YOLOv8OnnxDetector(model_path=model_path, num_threads=threads)
    load_ms = (time.perf_counter() - t0) * 1000.0

    for _ in range(warmup):
        detector.detect(frame)

    latencies_ms: list[float] = []
    det_counts: list[int] = []
    for _ in range(runs):
        t_start = time.perf_counter()
        dets = detector.detect(frame)
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
        det_counts.append(len(dets))

    temp_after = read_soc_temp()
    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
    mean_ms = statistics.mean(latencies_ms)
    return {
        "model": model_path.name,
        "input": f"{detector.input_w}x{detector.input_h}",
        "load_ms": load_ms,
        "mean_ms": mean_ms,
        "min_ms": min(latencies_ms),
        "p95_ms": sorted_lat[p95_idx],
        "max_ms": max(latencies_ms),
        "fps": 1000.0 / mean_ms,
        "temp_before": temp_before,
        "temp_after": temp_after,
        "detections": statistics.mean(det_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8n ONNX 640x640 vs 320x320")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    frame, source = capture_test_frame(320, 240)
    print(f"Frame source: {source} ({frame.shape[1]}x{frame.shape[0]}), threads={args.threads}, warmup={args.warmup}, runs={args.runs}")
    print(f"Throttled status: {read_throttled()}")

    models_dir = Path(args.models_dir)
    results = []
    for name in ("yolov8n.onnx", "yolov8n_320.onnx"):
        path = models_dir / name
        if path.is_file():
            results.append(bench_model(path, frame, args.warmup, args.runs, args.threads))

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"Peak process RSS: {rss_mb:.1f} MB\n")

    print("| Model | Input Size | Load (ms) | Mean (ms) | P95 (ms) | Min/Max (ms) | Throughput (FPS) | SoC Temp |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| `{r['model']}` | {r['input']} | {r['load_ms']:.1f} | {r['mean_ms']:.1f} | "
            f"{r['p95_ms']:.1f} | {r['min_ms']:.1f} / {r['max_ms']:.1f} | {r['fps']:.2f} | "
            f"{r['temp_before']} -> {r['temp_after']} |"
        )

    if len(results) == 2:
        speedup = results[0]["mean_ms"] / results[1]["mean_ms"]
        print(f"\nSpeedup (320x320 vs 640x640): {speedup:.2f}x faster")


if __name__ == "__main__":
    main()
