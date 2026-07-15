import logging

import keyboard

from whispr.config.schema import HotkeyMode
from whispr.events.bus import EventBus
from whispr.events.types import RecordStarted, RecordStopped

logger = logging.getLogger(__name__)


class HotkeyListener:
    """Global hotkey via the keyboard library. The `keyboard` package hooks all
    keyboards system-wide (no OS hotkey registration, so no registration
    conflicts); an unknown key name is the startup-validation failure mode."""

    def __init__(self, bus: EventBus, key: str, mode: HotkeyMode) -> None:
        self._bus = bus
        self._key = key
        self._mode = mode
        self._down = False
        self._toggled_on = False
        self._handles: list = []

    def start(self) -> None:
        try:
            keyboard.key_to_scan_codes(self._key)
        except ValueError as exc:
            raise ValueError(
                f"unknown hotkey {self._key!r}; fix the 'hotkey' value in your config"
            ) from exc
        self._handles = [
            keyboard.on_press_key(self._key, self._on_press),
            keyboard.on_release_key(self._key, self._on_release),
        ]
        logger.info("hotkey %s registered in %s mode", self._key, self._mode.value)

    def stop(self) -> None:
        for handle in self._handles:
            keyboard.unhook(handle)
        self._handles = []

    def _on_press(self, event) -> None:
        if self._down:  # OS auto-repeat
            return
        self._down = True
        if self._mode is HotkeyMode.HOLD:
            self._bus.publish(RecordStarted())
        else:
            self._toggled_on = not self._toggled_on
            self._bus.publish(RecordStarted() if self._toggled_on else RecordStopped())

    def _on_release(self, event) -> None:
        if not self._down:
            return
        self._down = False
        if self._mode is HotkeyMode.HOLD:
            self._bus.publish(RecordStopped())
