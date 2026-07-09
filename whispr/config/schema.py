from enum import Enum

from pydantic import BaseModel, Field


class HotkeyMode(str, Enum):
    HOLD = "hold"
    TOGGLE = "toggle"


class AudioConfig(BaseModel):
    device: int | str | None = None  # None = system default input device
    sample_rate: int = 16000


class SttConfig(BaseModel):
    model: str = "distil-large-v3"  # used on cuda
    cpu_model: str = "small.en"  # used on cpu
    device: str = "auto"  # auto | cuda | cpu


class InsertionConfig(BaseModel):
    strategy_order: list[str] = Field(default_factory=lambda: ["clipboard", "sendinput"])
    paste_settle_s: float = 0.3  # delay before restoring the clipboard after ctrl+v


class SoundsConfig(BaseModel):
    enabled: bool = True


class WhisprConfig(BaseModel):
    hotkey: str = "f8"
    mode: HotkeyMode = HotkeyMode.HOLD
    audio: AudioConfig = Field(default_factory=AudioConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    insertion: InsertionConfig = Field(default_factory=InsertionConfig)
    sounds: SoundsConfig = Field(default_factory=SoundsConfig)
    log_level: str = "INFO"
