from pathlib import Path

import pytest
from pydantic import ValidationError

from whispr.config.loader import load_config
from whispr.config.schema import HotkeyMode, WhisprConfig


def test_defaults():
    cfg = WhisprConfig()
    assert cfg.hotkey == "f8"
    assert cfg.mode is HotkeyMode.HOLD
    assert cfg.stt.model == "distil-large-v3"
    assert cfg.stt.cpu_model == "small.en"
    assert cfg.stt.device == "auto"
    assert cfg.audio.sample_rate == 16000
    assert cfg.insertion.strategy_order == ["clipboard", "sendinput"]
    assert cfg.sounds.enabled is True
    assert cfg.log_level == "INFO"


def test_yaml_overrides(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text("hotkey: f9\nmode: toggle\nstt:\n  device: cpu\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg.hotkey == "f9"
    assert cfg.mode is HotkeyMode.TOGGLE
    assert cfg.stt.device == "cpu"
    assert cfg.stt.model == "distil-large-v3"  # unset keys keep defaults


def test_invalid_mode_rejected(tmp_path: Path):
    path = tmp_path / "config.yaml"
    path.write_text("mode: shout\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")
