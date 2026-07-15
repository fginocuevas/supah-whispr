import numpy as np


class FakeCapture:
    def __init__(self, audio: np.ndarray) -> None:
        self.audio = audio
        self.started = 0
        self.stopped = 0

    def start(self) -> None:
        self.started += 1

    def stop(self) -> np.ndarray:
        self.stopped += 1
        return self.audio
