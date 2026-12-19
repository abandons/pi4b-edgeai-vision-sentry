"""Edge AI object detection abstraction and mock detector for Phase 0 dev."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Detection:
    """Single bounding-box detection result."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


class Detector(Protocol):
    """Protocol for vision detectors."""

    def detect(self, frame) -> list[Detection]:
        """Run inference on a single image frame."""
        ...


class MockDetector:
    """Deterministic detector for testing state transitions without camera/model."""

    def __init__(self) -> None:
        self._step = 0

    def detect(self, frame) -> list[Detection]:
        self._step += 1
        # Alternate between empty scene and person detection
        if self._step % 2 == 0:
            return [Detection(label="person", confidence=0.89, bbox=(60, 40, 180, 280))]
        return []
