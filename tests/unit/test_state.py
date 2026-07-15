import pytest

from whispr.events.bus import EventBus
from whispr.events.types import AppState, StateChanged
from whispr.state import StateMachine


def make_machine():
    bus = EventBus()
    bus.start()
    return StateMachine(bus), bus


def test_starts_idle():
    machine, bus = make_machine()
    assert machine.state is AppState.IDLE
    bus.stop()


def test_happy_path_walk():
    machine, bus = make_machine()
    for state in (
        AppState.RECORDING,
        AppState.TRANSCRIBING,
        AppState.INSERTING,
        AppState.IDLE,
    ):
        machine.transition_to(state)
    assert machine.state is AppState.IDLE
    bus.stop()


def test_invalid_transition_raises():
    machine, bus = make_machine()
    with pytest.raises(ValueError):
        machine.transition_to(AppState.INSERTING)  # IDLE -> INSERTING is not allowed
    assert machine.state is AppState.IDLE
    bus.stop()


def test_error_reachable_from_every_state():
    for path in ([], [AppState.RECORDING], [AppState.RECORDING, AppState.TRANSCRIBING]):
        machine, bus = make_machine()
        for state in path:
            machine.transition_to(state)
        machine.transition_to(AppState.ERROR)
        assert machine.state is AppState.ERROR
        bus.stop()


def test_error_only_goes_to_idle():
    machine, bus = make_machine()
    machine.transition_to(AppState.ERROR)
    with pytest.raises(ValueError):
        machine.transition_to(AppState.RECORDING)
    machine.transition_to(AppState.IDLE)
    assert machine.state is AppState.IDLE
    bus.stop()


def test_publishes_state_changed():
    machine, bus = make_machine()
    got = []
    bus.subscribe(StateChanged, got.append)
    machine.transition_to(AppState.RECORDING)
    bus.wait_idle()
    bus.stop()
    assert got == [StateChanged(old=AppState.IDLE, new=AppState.RECORDING)]
