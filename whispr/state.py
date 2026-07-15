import threading

from whispr.events.bus import EventBus
from whispr.events.types import AppState, StateChanged

_ALLOWED: dict[AppState, set[AppState]] = {
    AppState.IDLE: {AppState.RECORDING, AppState.ERROR},
    AppState.RECORDING: {AppState.TRANSCRIBING, AppState.IDLE, AppState.ERROR},
    AppState.TRANSCRIBING: {AppState.INSERTING, AppState.IDLE, AppState.ERROR},
    AppState.INSERTING: {AppState.IDLE, AppState.ERROR},
    AppState.ERROR: {AppState.IDLE},
}


class StateMachine:
    """Single source of truth for app state. UI and sounds subscribe to StateChanged."""

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._state = AppState.IDLE
        self._lock = threading.Lock()

    @property
    def state(self) -> AppState:
        return self._state

    def transition_to(self, new: AppState) -> None:
        with self._lock:
            if new not in _ALLOWED[self._state]:
                raise ValueError(f"invalid transition {self._state.name} -> {new.name}")
            old, self._state = self._state, new
        self._bus.publish(StateChanged(old=old, new=new))
