import numpy as np

from whispr.audio.capture import SoundDeviceCapture
from whispr.events.bus import EventBus
from whispr.events.types import DeviceLost


def test_callback_frames_are_concatenated_on_stop():
    bus = EventBus()
    capture = SoundDeviceCapture(bus)
    # Simulate the sounddevice callback without hardware; no stream was opened.
    frame = np.ones((160, 1), dtype=np.float32)
    capture._callback(frame, 160, None, None)
    capture._callback(frame * 2, 160, None, None)
    audio = capture.stop()
    assert audio.shape == (320,)
    assert audio[0] == 1.0
    assert audio[160] == 2.0


def test_stop_with_no_frames_returns_empty():
    bus = EventBus()
    capture = SoundDeviceCapture(bus)
    assert capture.stop().size == 0


def test_stream_failure_publishes_device_lost():
    bus = EventBus()
    bus.start()
    got = []
    bus.subscribe(DeviceLost, got.append)
    capture = SoundDeviceCapture(bus, device="no-such-device-xyz")
    try:
        capture.start()
    except Exception:
        pass  # start may also raise; the event is the contract under test
    bus.wait_idle()
    bus.stop()
    assert len(got) == 1
