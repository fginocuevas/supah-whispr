import logging

import numpy as np
import sounddevice as sd

from whispr.events.bus import EventBus
from whispr.events.types import DeviceLost

logger = logging.getLogger(__name__)


class SoundDeviceCapture:
    """Callback-based mic capture. The callback only appends frames; no work in it."""

    def __init__(
        self, bus: EventBus, device: int | str | None = None, sample_rate: int = 16000
    ) -> None:
        self._bus = bus
        self._device = device
        self._sample_rate = sample_rate
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None

    def start(self) -> None:
        self._frames = []
        try:
            self._stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                device=self._device,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            self._bus.publish(DeviceLost(detail=str(exc)))
            raise

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.warning("audio callback status: %s", status)
        self._frames.append(indata.copy().reshape(-1))

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:  # noqa: BLE001 - device vanished mid-recording
                self._bus.publish(DeviceLost(detail=str(exc)))
            finally:
                self._stream = None
        if not self._frames:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(self._frames)


if __name__ == "__main__":
    # Manual smoke test: record 2 seconds and print the shape.
    import time

    bus = EventBus()
    capture = SoundDeviceCapture(bus)
    capture.start()
    print("recording 2s...")
    time.sleep(2)
    audio = capture.stop()
    print(f"captured {audio.shape} samples, peak {abs(audio).max():.3f}")
