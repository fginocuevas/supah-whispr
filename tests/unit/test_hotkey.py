import pytest

from whispr.config.schema import HotkeyMode
from whispr.events.bus import EventBus
from whispr.events.types import RecordStarted, RecordStopped
from whispr.hotkey import HotkeyListener


def collect(bus: EventBus) -> list:
    got = []
    bus.subscribe(RecordStarted, got.append)
    bus.subscribe(RecordStopped, got.append)
    return got


def test_hold_mode_press_release_cycle():
    bus = EventBus()
    bus.start()
    got = collect(bus)
    listener = HotkeyListener(bus, "f8", HotkeyMode.HOLD)
    listener._on_press(None)
    listener._on_press(None)  # OS auto-repeat must be ignored
    listener._on_release(None)
    bus.wait_idle()
    bus.stop()
    assert got == [RecordStarted(), RecordStopped()]


def test_hold_mode_release_without_press_is_ignored():
    bus = EventBus()
    bus.start()
    got = collect(bus)
    listener = HotkeyListener(bus, "f8", HotkeyMode.HOLD)
    listener._on_release(None)
    bus.wait_idle()
    bus.stop()
    assert got == []


def test_toggle_mode_alternates():
    bus = EventBus()
    bus.start()
    got = collect(bus)
    listener = HotkeyListener(bus, "f8", HotkeyMode.TOGGLE)
    listener._on_press(None)
    listener._on_release(None)  # release is a no-op in toggle mode
    listener._on_press(None)
    bus.wait_idle()
    bus.stop()
    assert got == [RecordStarted(), RecordStopped()]


def test_toggle_mode_ignores_autorepeat_while_held():
    bus = EventBus()
    bus.start()
    got = collect(bus)
    listener = HotkeyListener(bus, "f8", HotkeyMode.TOGGLE)
    listener._on_press(None)
    listener._on_press(None)  # auto-repeat before release: no toggle
    listener._on_release(None)
    bus.wait_idle()
    bus.stop()
    assert got == [RecordStarted()]


def test_start_rejects_unknown_key():
    bus = EventBus()
    listener = HotkeyListener(bus, "not-a-real-key-xyz", HotkeyMode.HOLD)
    with pytest.raises(ValueError):
        listener.start()
