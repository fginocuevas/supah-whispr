import threading
import winsound


class SoundPlayer:
    """Short beeps for state feedback. winsound.Beep blocks, so play off-thread."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled

    def _play(self, *notes: tuple[int, int]) -> None:
        if not self._enabled:
            return

        def run() -> None:
            for freq, ms in notes:
                winsound.Beep(freq, ms)

        threading.Thread(target=run, name="sound", daemon=True).start()

    def start_cue(self) -> None:
        self._play((880, 120))

    def stop_cue(self) -> None:
        self._play((660, 120))

    def empty_cue(self) -> None:
        self._play((330, 180))

    def error_cue(self) -> None:
        self._play((220, 150), (220, 150))
