from typing import Protocol

import numpy as np


class AudioCapture(Protocol):
    def start(self) -> None: ...

    def stop(self) -> np.ndarray:
        """Return all audio captured since start() as float32 mono."""
        ...
