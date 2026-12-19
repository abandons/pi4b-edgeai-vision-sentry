"""Unit tests for AlertController state transitions."""

import unittest

from sentry.alert import AlertController, SentryState
from sentry.config import PinConfig
from sentry.detector import Detection


class TestAlertStateMachine(unittest.TestCase):
    def setUp(self) -> None:
        self.ctrl = AlertController(pins=PinConfig(), use_hardware=False)
        self.targets = ("person",)

    def test_safe_when_no_target(self) -> None:
        status = self.ctrl.update([], self.targets)
        self.assertEqual(status.state, SentryState.SAFE)
        self.assertTrue(status.green_led)
        self.assertFalse(status.red_led)
        self.assertFalse(status.buzzer_on)

    def test_alert_when_target_detected(self) -> None:
        det = [Detection(label="person", confidence=0.92, bbox=(0, 0, 100, 100))]
        status = self.ctrl.update(det, self.targets)
        self.assertEqual(status.state, SentryState.ALERT)
        self.assertFalse(status.green_led)
        self.assertTrue(status.red_led)
        self.assertTrue(status.buzzer_on)

    def test_muted_suppresses_buzzer_only(self) -> None:
        self.ctrl.toggle_mute()
        det = [Detection(label="person", confidence=0.92, bbox=(0, 0, 100, 100))]
        status = self.ctrl.update(det, self.targets)
        self.assertEqual(status.state, SentryState.MUTED)
        self.assertFalse(status.green_led)
        self.assertTrue(status.red_led)
        self.assertFalse(status.buzzer_on)


if __name__ == "__main__":
    unittest.main()
