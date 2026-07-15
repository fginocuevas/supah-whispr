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
    beeps = []
    monkeypatch.setattr(sounds_module.winsound, "Beep", lambda f, d: beeps.append((f, d)))
    player = SoundPlayer(enabled=True)
    player.start_cue()
    time.sleep(0.2)
    assert beeps == [(880, 120)]
