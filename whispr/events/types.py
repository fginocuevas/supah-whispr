from dataclasses import dataclass
from enum import Enum, auto


class AppState(Enum):
    IDLE = auto()
    RECORDING = auto()
    TRANSCRIBING = auto()
    INSERTING = auto()
    ERROR = auto()


@dataclass(frozen=True)
class Event:
    pass


@dataclass(frozen=True)
class RecordStarted(Event):
    pass


@dataclass(frozen=True)
class RecordStopped(Event):
    pass


@dataclass(frozen=True)
class StateChanged(Event):
    old: AppState
    new: AppState


@dataclass(frozen=True)
class DeviceLost(Event):
    detail: str


@dataclass(frozen=True)
class InsertionFailed(Event):
    text: str
