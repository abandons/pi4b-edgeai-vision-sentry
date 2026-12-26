"""Unit tests for AlertController state transitions and GPIO button binding."""

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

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

    def test_mute_resets_when_target_leaves(self) -> None:
        det = [Detection(label="person", confidence=0.92, bbox=(0, 0, 100, 100))]
        self.ctrl.update(det, self.targets)
        self.ctrl.toggle_mute()
        self.assertEqual(self.ctrl.update(det, self.targets).state, SentryState.MUTED)

        # Target leaves -> SAFE and mute resets automatically
        safe_status = self.ctrl.update([], self.targets)
        self.assertEqual(safe_status.state, SentryState.SAFE)
        self.assertFalse(safe_status.muted)
        self.assertFalse(self.ctrl.muted)

        # Next target triggers ALERT with buzzer again
        next_status = self.ctrl.update(det, self.targets)
        self.assertEqual(next_status.state, SentryState.ALERT)
        self.assertTrue(next_status.buzzer_on)

    def test_alert_hold_keeps_alarm_until_timeout(self) -> None:
        now = [10.0]
        ctrl = AlertController(
            pins=PinConfig(),
            use_hardware=False,
            alert_hold_seconds=2.0,
            clock=lambda: now[0],
        )
        det = [Detection(label="person", confidence=0.90, bbox=(0, 0, 80, 80))]

        self.assertEqual(ctrl.update(det, self.targets).state, SentryState.ALERT)

        # Target disappears, but within 2.0s hold window -> still ALERT
        now[0] = 11.5
        held = ctrl.update([], self.targets)
        self.assertEqual(held.state, SentryState.ALERT)
        self.assertTrue(held.buzzer_on)

        # Past 2.0s hold window -> returns to SAFE
        now[0] = 12.1
        cleared = ctrl.update([], self.targets)
        self.assertEqual(cleared.state, SentryState.SAFE)
        self.assertFalse(cleared.buzzer_on)

    def test_hardware_button_binds_and_toggles_mute(self) -> None:
        mock_gpiozero = types.ModuleType("gpiozero")
        mock_led = MagicMock()
        mock_output = MagicMock()
        mock_button = MagicMock()
        mock_gpiozero.LED = MagicMock(return_value=mock_led)
        mock_gpiozero.OutputDevice = MagicMock(return_value=mock_output)
        mock_gpiozero.Button = MagicMock(return_value=mock_button)

        with patch.dict(sys.modules, {"gpiozero": mock_gpiozero}):
            pins = PinConfig()
            ctrl = AlertController(pins=pins, use_hardware=True)

            mock_gpiozero.Button.assert_called_once_with(
                pins.button_mode,
                pull_up=True,
                bounce_time=0.2,
            )
            self.assertIsNotNone(mock_button.when_pressed)

            det = [Detection(label="person", confidence=0.90, bbox=(0, 0, 50, 50))]
            status = ctrl.update(det, self.targets)
            self.assertEqual(status.state, SentryState.ALERT)

            # Simulate physical button press via gpiozero callback
            mock_button.when_pressed()
            self.assertTrue(ctrl.muted)
            status = ctrl.update(det, self.targets)
            self.assertEqual(status.state, SentryState.MUTED)
            self.assertFalse(status.buzzer_on)

            ctrl.cleanup()
            mock_button.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
