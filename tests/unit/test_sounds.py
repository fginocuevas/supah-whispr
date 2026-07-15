import threading
import time

from whispr.ui import sounds as sounds_module
from whispr.ui.sounds import SoundPlayer


def test_disabled_player_never_beeps(monkeypatch):
    beeps = []
    monkeypatch.setattr(sounds_module.winsound, "Beep", lambda f, d: beeps.append((f, d)))
    player = SoundPlayer(enabled=False)
    player.start_cue()
    player.stop_cue()
    player.empty_cue()
    player.error_cue()
    time.sleep(0.1)
    assert beeps == []


def test_enabled_player_beeps_off_thread(monkeypatch):
    # A synchronous `_play` (winsound.Beep called in-line) would block start_cue()
    # for the full duration of the fake beep below. Prove the call returns almost
    # immediately while the "beep" is still in flight, then confirm it does land.
    beeps = []

    def slow_beep(freq: int, ms: int) -> None:
        time.sleep(0.3)
        beeps.append((freq, ms))

    monkeypatch.setattr(sounds_module.winsound, "Beep", slow_beep)
    player = SoundPlayer(enabled=True)

    start = time.monotonic()
    player.start_cue()
    elapsed = time.monotonic() - start

    assert elapsed < 0.1, "start_cue() blocked the caller; beep is not off-thread"
    assert beeps == [], "beep completed synchronously before start_cue() returned"

    deadline = time.monotonic() + 1.0
    while not beeps and time.monotonic() < deadline:
        time.sleep(0.01)

    assert beeps == [(880, 120)]


def test_enabled_player_beeps_on_background_thread(monkeypatch):
    # Complementary proof: record which thread actually executes winsound.Beep
    # and assert it isn't the calling thread.
    beep_threads: list[threading.Thread] = []
    monkeypatch.setattr(
        sounds_module.winsound,
        "Beep",
        lambda f, d: beep_threads.append(threading.current_thread()),
    )
    player = SoundPlayer(enabled=True)

    player.start_cue()

    deadline = time.monotonic() + 1.0
    while not beep_threads and time.monotonic() < deadline:
        time.sleep(0.01)

    assert beep_threads, "winsound.Beep was never called"
    assert beep_threads[0] is not threading.current_thread()
