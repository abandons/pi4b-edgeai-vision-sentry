"""Unit tests for AsyncDetector background inference worker."""

import time
import unittest

from sentry.detector import AsyncDetector, Detection


class _SlowStubDetector:
    """Stub detector that simulates slow inference and tracks submitted inputs."""

    def __init__(self, delay_s: float = 0.05) -> None:
        self.delay_s = delay_s
        self.seen_frames: list[object] = []

    def detect(self, frame: object) -> list[Detection]:
        self.seen_frames.append(frame)
        time.sleep(self.delay_s)
        return [Detection(label="person", confidence=0.95, bbox=(10, 20, 100, 120))]


class TestAsyncDetector(unittest.TestCase):
    def test_submit_does_not_block_and_updates_latest(self) -> None:
        stub = _SlowStubDetector(delay_s=0.05)
        worker = AsyncDetector(stub)
        worker.start()
        try:
            t0 = time.perf_counter()
            worker.submit("frame-1")
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.02)

            # Wait up to 0.5s for background inference to finish
            deadline = time.perf_counter() + 0.5
            count = 0
            detections: list[Detection] = []
            infer_ms = 0.0
            while time.perf_counter() < deadline:
                detections, infer_ms, count = worker.get_latest()
                if count >= 1:
                    break
                time.sleep(0.01)

            self.assertEqual(count, 1)
            self.assertEqual(len(detections), 1)
            self.assertEqual(detections[0].label, "person")
            self.assertGreater(infer_ms, 0.0)
        finally:
            worker.stop()
            self.assertFalse(worker.is_running)

    def test_single_slot_drops_stale_frames(self) -> None:
        stub = _SlowStubDetector(delay_s=0.06)
        worker = AsyncDetector(stub)
        worker.start()
        try:
            worker.submit("frame-1")
            time.sleep(0.01)  # Let worker pick up frame-1
            worker.submit("frame-2")
            worker.submit("frame-3")
            worker.submit("frame-4")

            deadline = time.perf_counter() + 0.5
            while time.perf_counter() < deadline:
                _, _, count = worker.get_latest()
                if count >= 2:
                    break
                time.sleep(0.01)

            # frame-2 and frame-3 should have been overwritten by frame-4
            self.assertIn("frame-1", stub.seen_frames)
            self.assertIn("frame-4", stub.seen_frames)
            self.assertLess(len(stub.seen_frames), 4)
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()
