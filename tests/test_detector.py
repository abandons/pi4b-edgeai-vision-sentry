"""Unit tests for YOLOv8 ONNX output decoding and NMS."""

import unittest

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - stdlib-only dev env
    np = None

from sentry.detector import decode_yolov8_output


@unittest.skipIf(np is None, "numpy is not installed in this Python environment")
class TestYoloV8Decoder(unittest.TestCase):
    def test_decode_filters_confidence_and_unletterboxes(self) -> None:
        # Simulate YOLOv8 output of shape (1, 84, 3) on a 320x320 letterbox
        # for an original 320x240 image (scale=1.0, pad=(0, 40)).
        raw = np.zeros((1, 84, 3), dtype=np.float32)

        # Anchor 0: person (class 0), high confidence, center (160, 160), size 100x100
        # In original 320x240 coords: y shifted by -40 -> (110, 70, 210, 170)
        raw[0, 0:4, 0] = [160.0, 160.0, 100.0, 100.0]
        raw[0, 4 + 0, 0] = 0.85

        # Anchor 1: overlapping person with lower confidence (should be suppressed by NMS)
        raw[0, 0:4, 1] = [162.0, 162.0, 100.0, 100.0]
        raw[0, 4 + 0, 1] = 0.60

        # Anchor 2: low confidence cup (class 41), below threshold 0.45
        raw[0, 0:4, 2] = [50.0, 50.0, 20.0, 20.0]
        raw[0, 4 + 41, 2] = 0.20

        dets = decode_yolov8_output(
            raw_output=raw,
            orig_shape=(240, 320),
            scale=1.0,
            pad=(0, 40),
            conf_threshold=0.45,
            iou_threshold=0.45,
        )

        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].label, "person")
        self.assertAlmostEqual(dets[0].confidence, 0.85, places=2)
        self.assertEqual(dets[0].bbox, (110, 70, 210, 170))


if __name__ == "__main__":
    unittest.main()
