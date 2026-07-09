# Whispr Phase 1: Push-to-Talk Dictation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hold a hotkey, speak, release, and clean English text appears in the focused Windows application, fully offline.

**Architecture:** An event-driven pipeline: a global hotkey publishes record events to an in-process bus; sounddevice captures audio; Silero VAD trims it; faster-whisper transcribes it; a deterministic formatter cleans it; an inserter chain (clipboard paste, then SendInput) delivers it. A state machine is the single source of truth, and a pystray tray icon plus winsound beeps reflect it. Spec: `docs/superpowers/specs/2026-07-09-whispr-phase1-dictation-design.md`.

**Tech Stack:** Python 3.12+ with `uv`, faster-whisper, silero-vad, sounddevice, keyboard, pyperclip, pystray, Pillow, pydantic, PyYAML, pytest.

## Global Constraints

- Python 3.12+, dependencies managed with `uv`. All commands below run from the repo root.
- The hot path (mic → STT → text insertion) never makes LLM calls or network I/O.
- Latency budgets, hotkey release to visible text, median: under 800 ms on CUDA (RTX 3070), under 1.5 s on forced CPU.
- English only. STT models: `distil-large-v3` on CUDA, `small.en` on CPU.
- Dictated words are never silently lost: on total insertion failure the text stays in the clipboard and the user is notified.
- Configuration comes from YAML validated by pydantic. No hardcoded values that belong in config.
- Type hints everywhere. Engines (capture, VAD, STT, inserter) sit behind Protocol interfaces and are replaceable by fakes in tests.
- Package layout simplifies the seed's `whispr/app/` nesting to a flat `whispr/` package. Phase 2 directories are created when Phase 2 needs them.
- Commit after every task (and at marked steps inside tasks). Commit messages use `feat:`/`test:`/`docs:`/`chore:` prefixes.
- This machine is the only test hardware: CUDA runs use the RTX 3070; CPU-floor runs force `device="cpu"`.
- GPU inference needs the CUDA 12 runtime DLLs (cuBLAS + cudart) that ctranslate2 does not bundle. They install via the `cuda` optional extra (`uv sync --extra cuda`) and are made loadable by `whispr.cuda.ensure_cuda_dll_path()`, which MUST run before `faster_whisper` is imported. This module already exists (committed 0d7063f); do not recreate it. CPU-only installs skip the extra and the helper no-ops.

## Decision checkpoint

Tasks 3 and 4 are research spikes. **After Task 4, stop and re-read both findings docs before continuing.** Defaults assumed by later tasks:

- Insertion strategy order is `["clipboard", "sendinput"]` (Task 12). If spike 1 found otherwise, change the default in `whispr/config/schema.py` and the findings-based notes in Task 12.
- Both hotkey modes transcribe on stop (Task 15). If spike 2 decided toggle mode needs chunked transcription, add a task for it based on the findings doc before executing Task 15.

---

### Task 1: Project bootstrap

**Files:**
- Create: `pyproject.toml` (via `uv init` then edit), `.gitignore`, `.python-version`
- Create: `tests/__init__.py` (empty), `tests/fixtures/.gitkeep` (empty)

**Interfaces:**
- Consumes: nothing.
- Produces: a `uv` project where `uv run pytest` and all imports work for every later task.

- [ ] **Step 1: Initialize the uv project**

```powershell
uv init --name whispr --python 3.12
Remove-Item main.py -ErrorAction SilentlyContinue  # uv init scaffolds a hello-world main.py; Task 16 writes the real one
```

- [ ] **Step 2: Replace pyproject.toml content**

```toml
[project]
name = "whispr"
version = "0.1.0"
description = "Local, offline push-to-talk dictation for Windows"
requires-python = ">=3.12"
dependencies = [
    "faster-whisper>=1.0",
    "silero-vad>=5.0",
    "sounddevice>=0.4",
    "numpy>=1.26",
    "keyboard>=0.13",
    "pyperclip>=1.8",
    "pystray>=0.19",
    "pillow>=10.0",
    "pydantic>=2.5",
    "pyyaml>=6.0",
]

[dependency-groups]
dev = ["pytest>=8.0"]

[tool.pytest.ini_options]
addopts = "-m 'not integration'"
markers = ["integration: requires real models, mic, or GPU"]
testpaths = ["tests"]
pythonpath = ["."]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["whispr"]
```

- [ ] **Step 3: Write .gitignore**

```gitignore
.venv/
__pycache__/
*.pyc
.pytest_cache/
logs/
dist/
```

- [ ] **Step 4: Install and verify**

Run: `uv sync`
Expected: resolves and installs without error (torch comes in via silero-vad; the default Windows wheel is CPU-only, which is fine because VAD runs on CPU).

Run: `uv run python -c "import faster_whisper, silero_vad, sounddevice, keyboard, pyperclip, pystray, pydantic, yaml; print('ok')"`
Expected: `ok`

Run: `uv run pytest`
Expected: `no tests ran` (exit code 5 is fine at this point).

- [ ] **Step 5: Commit**

```powershell
git add pyproject.toml uv.lock .gitignore .python-version tests/
git commit -m "chore: bootstrap uv project with Phase 1 dependencies"
```

---

### Task 2: Walking skeleton (M0)

**Files:**
- Create: `scripts/skeleton_dictate.py`
- Create: `scripts/record_fixture.py`
- Create: `tests/fixtures/dictation_short.wav` (recorded manually in Step 4)

**Interfaces:**
- Consumes: Task 1's environment.
- Produces: proof of end-to-end dictation, a first latency number, and the WAV fixture `tests/fixtures/dictation_short.wav` containing the spoken phrase "hello world this is a whisper test fixture" (used by Tasks 9, 10, 18).

- [ ] **Step 1: Write the skeleton script**

`scripts/skeleton_dictate.py`:

```python
"""M0 walking skeleton: hold F8, speak, release, text pastes into the focused app."""

import time

import keyboard
import numpy as np
import pyperclip
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
KEY = "f8"


def load_model() -> WhisperModel:
    try:
        model = WhisperModel("distil-large-v3", device="cuda", compute_type="float16")
        print("model loaded on cuda")
        return model
    except Exception as exc:  # noqa: BLE001 - any CUDA failure falls back to CPU
        print(f"cuda unavailable ({exc}); falling back to cpu")
        return WhisperModel("small.en", device="cpu", compute_type="int8")


class Recorder:
    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []
        self.stream: sd.InputStream | None = None

    def start(self) -> None:
        self.frames = []
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=self._callback
        )
        self.stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        self.frames.append(indata.copy().reshape(-1))

    def stop(self) -> np.ndarray:
        assert self.stream is not None
        self.stream.stop()
        self.stream.close()
        return np.concatenate(self.frames) if self.frames else np.empty(0, np.float32)


def paste(text: str) -> None:
    previous = pyperclip.paste()
    pyperclip.copy(text)
    keyboard.send("ctrl+v")
    time.sleep(0.3)  # let the target app read the clipboard before restoring
    pyperclip.copy(previous)


def main() -> None:
    model = load_model()
    recorder = Recorder()
    down = False

    def on_press(event) -> None:
        nonlocal down
        if down:  # ignore OS key auto-repeat
            return
        down = True
        recorder.start()
        print("recording...")

    def on_release(event) -> None:
        nonlocal down
        if not down:
            return
        down = False
        t0 = time.perf_counter()
        audio = recorder.stop()
        segments, _info = model.transcribe(audio, language="en", beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        stt_s = time.perf_counter() - t0
        if text:
            paste(text)
        total_s = time.perf_counter() - t0
        print(
            f"[latency] stt={stt_s:.2f}s total={total_s:.2f}s "
            f"audio={len(audio) / SAMPLE_RATE:.1f}s text={text!r}"
        )

    keyboard.on_press_key(KEY, on_press)
    keyboard.on_release_key(KEY, on_release)
    print(f"hold {KEY} to dictate; ctrl+c in this console to quit")
    keyboard.wait()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write the fixture recording script**

`scripts/record_fixture.py`:

```python
"""Record a WAV test fixture. Speak the printed phrase while it records."""

import sys
import wave

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
SECONDS = 6
PHRASE = "hello world this is a whisper test fixture"


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/dictation_short.wav"
    print(f'Recording {SECONDS}s. Say: "{PHRASE}"')
    audio = sd.rec(int(SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    pcm = (np.clip(audio[:, 0], -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(out_path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Manual test in Notepad**

Run: `uv run python scripts/skeleton_dictate.py`
(First run downloads the model to the HuggingFace cache; that is a one-time network use for installation, not runtime.)

Procedure: open Notepad, click into it, hold F8, say "testing the walking skeleton", release. 
Expected: the text appears in Notepad, the console prints a `[latency]` line, and the clipboard is restored (copy something first to verify). Note the `stt=` number; on CUDA it should already be well under 1 s.

- [ ] **Step 4: Record the test fixture**

Run: `uv run python scripts/record_fixture.py`
Speak the phrase exactly: "hello world this is a whisper test fixture".
Expected: `wrote tests/fixtures/dictation_short.wav`. Verify by playing the file or re-running the skeleton check below.

Run: `uv run python -c "import wave; w = wave.open('tests/fixtures/dictation_short.wav'); print(w.getframerate(), w.getnframes())"`
Expected: `16000 96000`

- [ ] **Step 5: Commit**

```powershell
git add scripts/ tests/fixtures/dictation_short.wav
git commit -m "feat: M0 walking skeleton dictation and fixture recorder"
```

---

### Task 3: Spike 1, insertion matrix (M1)

**Files:**
- Modify: `scripts/skeleton_dictate.py` (add `--method` flag and SendInput path)
- Create: `docs/spikes/spike-1-text-insertion.md`

**Interfaces:**
- Consumes: Task 2's skeleton.
- Produces: `send_unicode(text: str) -> bool` (the exact code Task 12 packages) and the decided insertion strategy order used by Task 12.

- [ ] **Step 1: Add SendInput and a method flag to the skeleton**

In `scripts/skeleton_dictate.py`, add below the imports:

```python
import argparse
import ctypes
import ctypes.wintypes as wintypes

KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_KEYUP = 0x0002
INPUT_KEYBOARD = 1


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUTUNION)]


def send_unicode(text: str) -> bool:
    """Inject text as unicode keystrokes via SendInput. Returns True if all events landed."""
    data = text.encode("utf-16-le")
    units = [data[i] | (data[i + 1] << 8) for i in range(0, len(data), 2)]
    inputs: list[_INPUT] = []
    for unit in units:
        for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
            inputs.append(
                _INPUT(INPUT_KEYBOARD, _INPUTUNION(ki=_KEYBDINPUT(0, unit, flags, 0, None)))
            )
    array = (_INPUT * len(inputs))(*inputs)
    sent = ctypes.windll.user32.SendInput(len(array), array, ctypes.sizeof(_INPUT))
    return sent == len(array)
```

Replace the `if text: paste(text)` line in `on_release` with:

```python
        if text:
            if ARGS.method == "clipboard":
                paste(text)
            else:
                ok = send_unicode(text)
                if not ok:
                    print("sendinput reported partial injection")
```

And replace the `if __name__ == "__main__":` block with:

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["clipboard", "sendinput"], default="clipboard")
    ARGS = parser.parse_args()
    main()
```

- [ ] **Step 2: Smoke both methods in Notepad**

Run: `uv run python scripts/skeleton_dictate.py --method clipboard` then dictate into Notepad.
Run: `uv run python scripts/skeleton_dictate.py --method sendinput` then dictate into Notepad.
Expected: text lands both times.

- [ ] **Step 3: Create the findings doc with the matrix**

`docs/spikes/spike-1-text-insertion.md`:

```markdown
# Spike 1: text insertion reliability

Date: <fill in>. Method: dictate the phrase "the quick brown fox" into each
target using `scripts/skeleton_dictate.py --method <m>`, twice per cell.
Result values: OK (text correct), PARTIAL (garbled/missing chars), FAIL
(nothing inserted), plus a note.

| Target | clipboard | sendinput | Notes |
|---|---|---|---|
| Win32: Notepad | | | |
| Electron: VS Code editor pane | | | |
| Browser: Chrome, a Google Docs page | | | |
| UWP: Windows Search box (Win key, type into it) | | | |
| Terminal: Windows Terminal (PowerShell prompt) | | | |
| Elevated: Notepad run as administrator | | | |

## Failure detection

How does each method's caller know insertion did not land?
- clipboard: <observations: exceptions raised? silent no-op?>
- sendinput: <observations: SendInput return count, UIPI behavior on elevated windows>

## Decision

- Default strategy order: <clipboard first / sendinput first>, because <evidence>.
- Failure detection approach for Phase 1: <e.g. SendInput return count; clipboard
  paste treated as fire-and-forget with exception handling only>.
- Confidence: <high/medium/low> based on <n> runs per cell.

## Assumptions carried forward

<list, each with a confidence level>
```

- [ ] **Step 4: Run the matrix and fill in the doc**

Procedure: for each of the six targets, focus the target, dictate the phrase twice per method, record the cell. For the elevated target, expect both methods to fail unless the script also runs elevated (Windows UIPI blocks input to higher-integrity windows); record what actually happens, then retest once with the console running as administrator and note the difference.

Expected outcome: every cell filled, the Decision section completed with the chosen default order and failure-detection approach.

- [ ] **Step 5: Commit**

```powershell
git add scripts/skeleton_dictate.py docs/spikes/spike-1-text-insertion.md
git commit -m "docs: spike 1 findings, insertion matrix and default strategy decision"
```

---

### Task 4: Spike 2, streaming vs on-release (M2)

**Files:**
- Create: `scripts/spike_streaming.py`
- Create: `docs/spikes/spike-2-streaming-stt.md`

**Interfaces:**
- Consumes: Task 2's skeleton patterns.
- Produces: the decision on whether toggle mode needs chunked transcription (gates the Decision checkpoint before Task 15).

- [ ] **Step 1: Write the comparison script**

`scripts/spike_streaming.py`:

```python
"""Spike 2: transcribe-on-release vs chunked transcription during recording.

Hold F8, speak for the target duration, release. Prints two numbers:
t_first (release -> first text available) and t_complete (release -> all text).
In chunked mode, audio is transcribed in 3-second chunks while recording, so
only the tail remains at release. Chunk boundaries can split words; that
quality cost is part of what this spike evaluates.
"""

import argparse
import time

import keyboard
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
KEY = "f8"
CHUNK_SECONDS = 3.0


def transcribe(model: WhisperModel, audio: np.ndarray) -> str:
    segments, _info = model.transcribe(audio, language="en", beam_size=1)
    return " ".join(seg.text.strip() for seg in segments).strip()


def main(mode: str) -> None:
    try:
        model = WhisperModel("distil-large-v3", device="cuda", compute_type="float16")
    except Exception:  # noqa: BLE001
        model = WhisperModel("small.en", device="cpu", compute_type="int8")

    frames: list[np.ndarray] = []
    stream: sd.InputStream | None = None
    recording = False
    parts: list[str] = []
    consumed = 0  # samples already transcribed in chunked mode

    def callback(indata, n, time_info, status) -> None:
        frames.append(indata.copy().reshape(-1))

    def on_press(event) -> None:
        nonlocal stream, recording, consumed
        if recording:
            return
        recording = True
        frames.clear()
        parts.clear()
        consumed = 0
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback
        )
        stream.start()
        print("recording...")

    def on_release(event) -> None:
        nonlocal recording
        if not recording:
            return
        recording = False
        t0 = time.perf_counter()
        stream.stop()
        stream.close()
        audio = np.concatenate(frames) if frames else np.empty(0, np.float32)
        if mode == "onrelease":
            text = transcribe(model, audio)
            t_first = t_complete = time.perf_counter() - t0
        else:
            tail = audio[consumed:]
            if tail.size:
                parts.append(transcribe(model, tail))
            t_first = t_complete = time.perf_counter() - t0
            text = " ".join(p for p in parts if p)
        print(
            f"[{mode}] audio={audio.size / SAMPLE_RATE:.1f}s "
            f"t_first={t_first:.2f}s t_complete={t_complete:.2f}s\n  text={text!r}"
        )

    keyboard.on_press_key(KEY, on_press)
    keyboard.on_release_key(KEY, on_release)
    print(f"mode={mode}; hold {KEY}, speak, release. ctrl+c to quit.")

    chunk_samples = int(CHUNK_SECONDS * SAMPLE_RATE)
    while True:
        time.sleep(0.1)
        if mode == "chunked" and recording:
            available = sum(f.size for f in frames)
            if available - consumed >= chunk_samples:
                snapshot = np.concatenate(frames)
                chunk = snapshot[consumed : consumed + chunk_samples]
                consumed += chunk_samples
                t0 = time.perf_counter()
                parts.append(transcribe(model, chunk))
                print(f"  chunk transcribed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["onrelease", "chunked"], default="onrelease")
    args = parser.parse_args()
    main(args.mode)
```

- [ ] **Step 2: Run the comparison**

For each mode (`--mode onrelease`, `--mode chunked`), dictate three lengths: about 5 s, about 20 s, and about 60 s of continuous speech (read from any article). Record `t_first`, `t_complete`, and transcript quality (chunk-boundary word damage in chunked mode) for each run.

Run: `uv run python scripts/spike_streaming.py --mode onrelease`
Run: `uv run python scripts/spike_streaming.py --mode chunked`

- [ ] **Step 3: Write the findings doc**

`docs/spikes/spike-2-streaming-stt.md`:

```markdown
# Spike 2: streaming vs transcribe-on-release

Date: <fill in>. Device used: <cuda/cpu>. Script: scripts/spike_streaming.py.

| Dictation length | on-release t_complete | chunked t_first | chunked t_complete | chunked quality notes |
|---|---|---|---|---|
| ~5 s | | | | |
| ~20 s | | | | |
| ~60 s | | | | |

## Decision

- Hold mode: <on-release / chunked>, because <evidence>.
- Toggle mode (long dictations): <on-release is acceptable / chunked transcription
  needed above N seconds>, because <evidence>.
- If chunked is needed: chunk size <n>s, boundary handling <approach>.
- Confidence: <high/medium/low>.
```

- [ ] **Step 4: Commit, then STOP at the decision checkpoint**

```powershell
git add scripts/spike_streaming.py docs/spikes/spike-2-streaming-stt.md
git commit -m "docs: spike 2 findings, streaming vs on-release decision"
```

Now apply the Decision checkpoint at the top of this plan: reconcile Tasks 12 and 15 with both findings docs before continuing.

---

### Task 5: Package scaffold and config (M3)

**Files:**
- Create: `whispr/__init__.py`, `whispr/config/__init__.py`, `whispr/events/__init__.py`, `whispr/audio/__init__.py`, `whispr/vad/__init__.py`, `whispr/transcription/__init__.py`, `whispr/automation/__init__.py`, `whispr/ui/__init__.py` (all empty)
- Create: `whispr/config/schema.py`, `whispr/config/loader.py`, `whispr/logging_setup.py`
- Create: `configs/default.yaml`
- Test: `tests/unit/__init__.py` (empty), `tests/unit/test_config.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `WhisprConfig` (fields: `hotkey: str`, `mode: HotkeyMode`, `audio: AudioConfig`, `stt: SttConfig`, `insertion: InsertionConfig`, `sounds: SoundsConfig`, `log_level: str`), `HotkeyMode.HOLD/.TOGGLE`, `load_config(path: Path) -> WhisprConfig`, `setup_logging(level: str) -> None`. Tasks 10, 13, 16 consume these.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_config.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr'`.

- [ ] **Step 3: Implement schema, loader, logging setup, default config**

`whispr/config/schema.py`:

```python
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
```

`whispr/config/loader.py`:

```python
from pathlib import Path

import yaml

from whispr.config.schema import WhisprConfig


def load_config(path: Path) -> WhisprConfig:
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return WhisprConfig.model_validate(data)
```

`whispr/logging_setup.py`:

```python
import logging
from pathlib import Path


def setup_logging(level: str) -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/whispr.log", encoding="utf-8"),
        ],
    )
```

`configs/default.yaml`:

```yaml
hotkey: f8
mode: hold  # hold | toggle
audio:
  device: null  # null = system default microphone
  sample_rate: 16000
stt:
  model: distil-large-v3
  cpu_model: small.en
  device: auto  # auto | cuda | cpu
insertion:
  strategy_order: [clipboard, sendinput]
  paste_settle_s: 0.3
sounds:
  enabled: true
log_level: INFO
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_config.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```powershell
git add whispr/ configs/ tests/unit/
git commit -m "feat: package scaffold, pydantic config schema and YAML loader"
```

---

### Task 6: Event types and event bus

**Files:**
- Create: `whispr/events/types.py`, `whispr/events/bus.py`
- Test: `tests/unit/test_bus.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `AppState` enum (`IDLE, RECORDING, TRANSCRIBING, INSERTING, ERROR`); frozen dataclass events `RecordStarted()`, `RecordStopped()`, `StateChanged(old: AppState, new: AppState)`, `DeviceLost(detail: str)`, `InsertionFailed(text: str)`; `EventBus` with `start() -> None`, `stop(timeout: float = 5.0) -> None`, `subscribe(event_type: type, handler: Callable[[Event], None]) -> None`, `publish(event: Event) -> None`, `wait_idle() -> None`. Every later task consumes these.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_bus.py`:

```python
from whispr.events.bus import EventBus
from whispr.events.types import DeviceLost, RecordStarted, RecordStopped


def make_bus():
    bus = EventBus()
    bus.start()
    return bus


def test_subscriber_receives_published_event():
    bus = make_bus()
    got = []
    bus.subscribe(RecordStarted, got.append)
    bus.publish(RecordStarted())
    bus.wait_idle()
    bus.stop()
    assert got == [RecordStarted()]


def test_events_route_by_type():
    bus = make_bus()
    started, stopped = [], []
    bus.subscribe(RecordStarted, started.append)
    bus.subscribe(RecordStopped, stopped.append)
    bus.publish(RecordStopped())
    bus.wait_idle()
    bus.stop()
    assert started == []
    assert stopped == [RecordStopped()]


def test_handler_exception_does_not_stop_dispatch():
    bus = make_bus()
    got = []

    def bad(event):
        raise RuntimeError("boom")

    bus.subscribe(DeviceLost, bad)
    bus.subscribe(DeviceLost, got.append)
    bus.publish(DeviceLost(detail="x"))
    bus.wait_idle()
    bus.stop()
    assert got == [DeviceLost(detail="x")]


def test_stop_drains_pending_events():
    bus = make_bus()
    got = []
    bus.subscribe(RecordStarted, got.append)
    for _ in range(50):
        bus.publish(RecordStarted())
    bus.stop()
    assert len(got) == 50
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_bus.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.events.types'`.

- [ ] **Step 3: Implement types and bus**

`whispr/events/types.py`:

```python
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
```

`whispr/events/bus.py`:

```python
import logging
import queue
import threading
from collections import defaultdict
from collections.abc import Callable

from whispr.events.types import Event

logger = logging.getLogger(__name__)

_STOP = object()


class EventBus:
    """In-process pub/sub. publish() enqueues; a dispatcher thread delivers serially.

    All pipeline work runs on the dispatcher thread, which keeps publishers
    (keyboard hook thread, audio callback thread) non-blocking.
    """

    def __init__(self) -> None:
        self._handlers: dict[type, list[Callable[[Event], None]]] = defaultdict(list)
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    def subscribe(self, event_type: type, handler: Callable[[Event], None]) -> None:
        self._handlers[event_type].append(handler)

    def publish(self, event: Event) -> None:
        self._queue.put(event)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._dispatch_loop, name="bus", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread is None:
            return
        self._queue.put(_STOP)
        self._thread.join(timeout=timeout)
        self._thread = None

    def wait_idle(self) -> None:
        self._queue.join()

    def _dispatch_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                for handler in self._handlers[type(item)]:
                    try:
                        handler(item)
                    except Exception:  # noqa: BLE001 - one bad handler must not kill the bus
                        logger.exception("handler failed for %r", item)
            finally:
                self._queue.task_done()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_bus.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```powershell
git add whispr/events/ tests/unit/test_bus.py
git commit -m "feat: typed events and threaded event bus"
```

---

### Task 7: State machine

**Files:**
- Create: `whispr/state.py`
- Test: `tests/unit/test_state.py`

**Interfaces:**
- Consumes: `EventBus`, `AppState`, `StateChanged` from Task 6.
- Produces: `StateMachine(bus: EventBus)` with property `state: AppState` and `transition_to(new: AppState) -> None` (raises `ValueError` on an invalid transition, publishes `StateChanged`). Task 15 and 16 consume it.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_state.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_state.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.state'`.

- [ ] **Step 3: Implement the state machine**

`whispr/state.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_state.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```powershell
git add whispr/state.py tests/unit/test_state.py
git commit -m "feat: app state machine with validated transitions"
```

---

### Task 8: Formatter

**Files:**
- Create: `whispr/transcription/formatter.py`
- Test: `tests/unit/test_formatter.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `format_transcript(text: str) -> str` (pure function). Tasks 15 and 18 consume it.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_formatter.py`:

```python
from whispr.transcription.formatter import format_transcript


def test_collapses_whitespace():
    assert format_transcript("hello   world\n foo") == "Hello world foo"


def test_capitalizes_first_letter():
    assert format_transcript("hello there.") == "Hello there."


def test_already_clean_text_unchanged():
    assert format_transcript("The quick brown fox.") == "The quick brown fox."


def test_empty_and_whitespace_only_become_empty():
    assert format_transcript("") == ""
    assert format_transcript("   \n  ") == ""


def test_strips_whisper_noise_markers():
    assert format_transcript("[BLANK_AUDIO] hello (music) there") == "Hello there"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_formatter.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.transcription.formatter'`.

- [ ] **Step 3: Implement the formatter**

`whispr/transcription/formatter.py`:

```python
import re

# Non-speech markers Whisper sometimes emits, e.g. [BLANK_AUDIO], (music), [NOISE]
_NOISE_MARKERS = re.compile(r"[\[(][A-Za-z_ ]+[\])]")
_WHITESPACE = re.compile(r"\s+")


def format_transcript(text: str) -> str:
    """Deterministic cleanup of raw STT output. Pure function, no I/O."""
    text = _NOISE_MARKERS.sub(" ", text)
    text = _WHITESPACE.sub(" ", text).strip()
    if not text:
        return ""
    return text[0].upper() + text[1:]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_formatter.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add whispr/transcription/formatter.py tests/unit/test_formatter.py
git commit -m "feat: deterministic transcript formatter"
```

---

### Task 9: VAD wrapper

**Files:**
- Create: `whispr/vad/base.py`, `whispr/vad/silero.py`
- Test: `tests/unit/test_vad.py`, `tests/conftest.py`

**Interfaces:**
- Consumes: the WAV fixture from Task 2.
- Produces: `Vad` Protocol with `trim(audio: np.ndarray, sample_rate: int) -> np.ndarray`; `SileroVad()` implementation returning an empty array when no speech is found. Tasks 15 and 18 consume it. Also `load_fixture() -> np.ndarray` in `tests/conftest.py`, consumed by Task 10's integration test.

- [ ] **Step 1: Write conftest helper and failing tests**

`tests/conftest.py`:

```python
import wave
from pathlib import Path

import numpy as np
import pytest

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "dictation_short.wav"


def load_fixture() -> np.ndarray:
    with wave.open(str(FIXTURE_PATH), "rb") as wav:
        assert wav.getframerate() == 16000
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


@pytest.fixture
def fixture_audio() -> np.ndarray:
    return load_fixture()
```

`tests/unit/test_vad.py`:

```python
import numpy as np

from whispr.vad.silero import SileroVad


def test_silence_returns_empty():
    vad = SileroVad()
    silence = np.zeros(16000, dtype=np.float32)  # 1s of silence
    assert vad.trim(silence, 16000).size == 0


def test_fixture_speech_survives_trim(fixture_audio):
    vad = SileroVad()
    trimmed = vad.trim(fixture_audio, 16000)
    assert trimmed.size > 0
    assert trimmed.size <= fixture_audio.size
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_vad.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.vad.silero'`.

- [ ] **Step 3: Implement the VAD wrapper**

`whispr/vad/base.py`:

```python
from typing import Protocol

import numpy as np


class Vad(Protocol):
    def trim(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Return audio trimmed to the speech region; empty array if no speech."""
        ...
```

`whispr/vad/silero.py`:

```python
import numpy as np
from silero_vad import get_speech_timestamps, load_silero_vad


class SileroVad:
    """Trims leading and trailing silence; keeps pauses between speech regions."""

    def __init__(self) -> None:
        self._model = load_silero_vad()

    def trim(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio.size == 0:
            return audio
        timestamps = get_speech_timestamps(audio, self._model, sampling_rate=sample_rate)
        if not timestamps:
            return np.empty(0, dtype=np.float32)
        return audio[timestamps[0]["start"] : timestamps[-1]["end"]]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_vad.py -v`
Expected: 2 passed (the Silero model ships inside the package; no download).

- [ ] **Step 5: Commit**

```powershell
git add whispr/vad/ tests/conftest.py tests/unit/test_vad.py
git commit -m "feat: silero VAD wrapper with silence trim"
```

---

### Task 10: STT engine

**Files:**
- Create: `whispr/transcription/base.py`, `whispr/transcription/faster_whisper_engine.py`
- Test: `tests/unit/test_stt_contract.py`, `tests/integration/__init__.py` (empty), `tests/integration/test_stt_real.py`, `tests/fakes.py`

**Interfaces:**
- Consumes: `SttConfig` from Task 5, `load_fixture` from Task 9.
- Produces: `TranscriptionResult(text: str, audio_s: float, elapsed_s: float)` frozen dataclass; `SttEngine` Protocol with `transcribe(audio: np.ndarray) -> TranscriptionResult`; `FasterWhisperEngine(cfg: SttConfig)` with attribute `device: str` (resolved `"cuda"` or `"cpu"`); `FakeStt(text: str)` in `tests/fakes.py`. Tasks 15, 16, 18 consume these.

- [ ] **Step 1: Write the failing tests and the first fake**

`tests/fakes.py`:

```python
"""Shared fakes implementing the engine protocols. Grown by Tasks 10-15."""

import numpy as np

from whispr.transcription.base import TranscriptionResult


class FakeStt:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[np.ndarray] = []

    def transcribe(self, audio: np.ndarray) -> TranscriptionResult:
        self.calls.append(audio)
        return TranscriptionResult(text=self.text, audio_s=audio.size / 16000, elapsed_s=0.01)
```

`tests/unit/test_stt_contract.py`:

```python
import numpy as np

from tests.fakes import FakeStt
from whispr.transcription.base import TranscriptionResult


def test_fake_satisfies_contract():
    engine = FakeStt("hello")
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert isinstance(result, TranscriptionResult)
    assert result.text == "hello"
    assert result.audio_s == 1.0
```

`tests/integration/test_stt_real.py`:

```python
import pytest

from tests.conftest import load_fixture
from whispr.config.schema import SttConfig
from whispr.transcription.faster_whisper_engine import FasterWhisperEngine


@pytest.mark.integration
def test_transcribes_fixture_on_resolved_device():
    engine = FasterWhisperEngine(SttConfig())
    result = engine.transcribe(load_fixture())
    assert "hello world" in result.text.lower()
    assert result.elapsed_s > 0


@pytest.mark.integration
def test_forced_cpu_uses_cpu_model():
    engine = FasterWhisperEngine(SttConfig(device="cpu"))
    assert engine.device == "cpu"
    result = engine.transcribe(load_fixture())
    assert "hello" in result.text.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_stt_contract.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.transcription.base'`.

- [ ] **Step 3: Implement base types and the engine**

`whispr/transcription/base.py`:

```python
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    audio_s: float  # duration of the input audio
    elapsed_s: float  # wall time the transcription took


class SttEngine(Protocol):
    def transcribe(self, audio: np.ndarray) -> TranscriptionResult: ...
```

`whispr/transcription/faster_whisper_engine.py`:

```python
import logging
from time import perf_counter

import numpy as np

from whispr.config.schema import SttConfig
from whispr.cuda import ensure_cuda_dll_path
from whispr.transcription.base import TranscriptionResult

ensure_cuda_dll_path()  # register CUDA DLL dirs before faster-whisper loads ctranslate2

from faster_whisper import WhisperModel  # noqa: E402

logger = logging.getLogger(__name__)


class FasterWhisperEngine:
    """faster-whisper wrapper. Loads once, stays warm. Resolves cuda with cpu fallback."""

    def __init__(self, cfg: SttConfig) -> None:
        self.device: str = ""
        self._model = self._load(cfg)

    def _load(self, cfg: SttConfig) -> WhisperModel:
        if cfg.device in ("auto", "cuda"):
            try:
                model = WhisperModel(cfg.model, device="cuda", compute_type="float16")
                self.device = "cuda"
                logger.info("STT model %s loaded on cuda", cfg.model)
                return model
            except Exception as exc:  # noqa: BLE001 - any CUDA failure falls back
                if cfg.device == "cuda":
                    raise RuntimeError(f"CUDA requested but unavailable: {exc}") from exc
                logger.warning("cuda unavailable (%s); falling back to cpu", exc)
        model = WhisperModel(cfg.cpu_model, device="cpu", compute_type="int8")
        self.device = "cpu"
        logger.info("STT model %s loaded on cpu", cfg.cpu_model)
        return model

    def transcribe(self, audio: np.ndarray) -> TranscriptionResult:
        t0 = perf_counter()
        segments, _info = self._model.transcribe(audio, language="en", beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return TranscriptionResult(
            text=text, audio_s=audio.size / 16000, elapsed_s=perf_counter() - t0
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_stt_contract.py -v`
Expected: 1 passed.

Run: `uv run pytest tests/integration/test_stt_real.py -m integration -v`
Expected: 2 passed (downloads models on first run; slow is fine).

- [ ] **Step 5: Commit**

```powershell
git add whispr/transcription/ tests/fakes.py tests/unit/test_stt_contract.py tests/integration/
git commit -m "feat: faster-whisper engine with cuda-to-cpu fallback"
```

---

### Task 11: Audio capture

**Files:**
- Create: `whispr/audio/base.py`, `whispr/audio/capture.py`
- Modify: `tests/fakes.py` (add `FakeCapture`)
- Test: `tests/unit/test_capture.py`

**Interfaces:**
- Consumes: `EventBus`, `DeviceLost` from Task 6.
- Produces: `AudioCapture` Protocol with `start() -> None` and `stop() -> np.ndarray`; `SoundDeviceCapture(bus: EventBus, device: int | str | None = None, sample_rate: int = 16000)` which publishes `DeviceLost(detail=...)` if the stream fails; `FakeCapture(audio: np.ndarray)` in `tests/fakes.py`. Tasks 15 and 16 consume these.

- [ ] **Step 1: Write the failing tests and the fake**

Append to `tests/fakes.py`:

```python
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
```

`tests/unit/test_capture.py`:

```python
import numpy as np

from whispr.audio.capture import SoundDeviceCapture
from whispr.events.bus import EventBus
from whispr.events.types import DeviceLost


def test_callback_frames_are_concatenated_on_stop():
    bus = EventBus()
    capture = SoundDeviceCapture(bus)
    # Simulate the sounddevice callback without hardware; no stream was opened.
    frame = np.ones((160, 1), dtype=np.float32)
    capture._callback(frame, 160, None, None)
    capture._callback(frame * 2, 160, None, None)
    audio = capture.stop()
    assert audio.shape == (320,)
    assert audio[0] == 1.0
    assert audio[160] == 2.0


def test_stop_with_no_frames_returns_empty():
    bus = EventBus()
    capture = SoundDeviceCapture(bus)
    assert capture.stop().size == 0


def test_stream_failure_publishes_device_lost():
    bus = EventBus()
    bus.start()
    got = []
    bus.subscribe(DeviceLost, got.append)
    capture = SoundDeviceCapture(bus, device="no-such-device-xyz")
    try:
        capture.start()
    except Exception:
        pass  # start may also raise; the event is the contract under test
    bus.wait_idle()
    bus.stop()
    assert len(got) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_capture.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.audio.capture'`.

- [ ] **Step 3: Implement capture**

`whispr/audio/base.py`:

```python
from typing import Protocol

import numpy as np


class AudioCapture(Protocol):
    def start(self) -> None: ...

    def stop(self) -> np.ndarray:
        """Return all audio captured since start() as float32 mono."""
        ...
```

`whispr/audio/capture.py`:

```python
import logging

import numpy as np
import sounddevice as sd

from whispr.events.bus import EventBus
from whispr.events.types import DeviceLost

logger = logging.getLogger(__name__)


class SoundDeviceCapture:
    """Callback-based mic capture. The callback only appends frames; no work in it."""

    def __init__(
        self, bus: EventBus, device: int | str | None = None, sample_rate: int = 16000
    ) -> None:
        self._bus = bus
        self._device = device
        self._sample_rate = sample_rate
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None

    def start(self) -> None:
        self._frames = []
        try:
            self._stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                device=self._device,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            self._bus.publish(DeviceLost(detail=str(exc)))
            raise

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            logger.warning("audio callback status: %s", status)
        self._frames.append(indata.copy().reshape(-1))

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:  # noqa: BLE001 - device vanished mid-recording
                self._bus.publish(DeviceLost(detail=str(exc)))
            finally:
                self._stream = None
        if not self._frames:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(self._frames)


if __name__ == "__main__":
    # Manual smoke test: record 2 seconds and print the shape.
    import time

    bus = EventBus()
    capture = SoundDeviceCapture(bus)
    capture.start()
    print("recording 2s...")
    time.sleep(2)
    audio = capture.stop()
    print(f"captured {audio.shape} samples, peak {abs(audio).max():.3f}")
```

- [ ] **Step 4: Run tests, then manual smoke**

Run: `uv run pytest tests/unit/test_capture.py -v`
Expected: 3 passed.

Run: `uv run python -m whispr.audio.capture` (speak during the 2 seconds)
Expected: `captured (32000,) samples` (approximately) with a nonzero peak.

- [ ] **Step 5: Commit**

```powershell
git add whispr/audio/ tests/fakes.py tests/unit/test_capture.py
git commit -m "feat: sounddevice capture with device-lost detection"
```

---

### Task 12: Inserters

**Files:**
- Create: `whispr/automation/base.py`, `whispr/automation/clipboard.py`, `whispr/automation/sendinput.py`, `whispr/automation/chain.py`
- Modify: `tests/fakes.py` (add `FakeInserter`)
- Test: `tests/unit/test_inserter_chain.py`

**Interfaces:**
- Consumes: `EventBus`, `InsertionFailed` from Task 6; the `send_unicode` code and strategy-order decision from Task 3 (spike 1). **If spike 1 chose a different default order, the config default in Task 5's `schema.py` must already have been updated at the Decision checkpoint.**
- Produces: `Inserter` Protocol (`name: str`, `insert(text: str) -> bool`); `ClipboardPasteInserter(paste_settle_s: float = 0.3)`; `SendInputInserter()`; `InserterChain(inserters: list[Inserter], bus: EventBus)` with `insert(text: str) -> bool` that on total failure copies the text to the clipboard, publishes `InsertionFailed(text=...)`, and returns `False`; `FakeInserter(succeed: bool)` in `tests/fakes.py`. Tasks 15 and 16 consume these.

- [ ] **Step 1: Write the failing tests and the fake**

Append to `tests/fakes.py`:

```python
class FakeInserter:
    def __init__(self, succeed: bool, name: str = "fake") -> None:
        self.succeed = succeed
        self.name = name
        self.calls: list[str] = []

    def insert(self, text: str) -> bool:
        self.calls.append(text)
        return self.succeed
```

`tests/unit/test_inserter_chain.py`:

```python
from tests.fakes import FakeInserter
from whispr.automation import chain as chain_module
from whispr.automation.chain import InserterChain
from whispr.events.bus import EventBus
from whispr.events.types import InsertionFailed


def make_bus():
    bus = EventBus()
    bus.start()
    return bus


def test_first_success_short_circuits():
    bus = make_bus()
    first, second = FakeInserter(True), FakeInserter(True)
    assert InserterChain([first, second], bus).insert("hi") is True
    bus.stop()
    assert first.calls == ["hi"]
    assert second.calls == []


def test_falls_through_to_second_strategy():
    bus = make_bus()
    first, second = FakeInserter(False), FakeInserter(True)
    assert InserterChain([first, second], bus).insert("hi") is True
    bus.stop()
    assert second.calls == ["hi"]


def test_exception_in_strategy_falls_through():
    bus = make_bus()

    class Exploding:
        name = "boom"

        def insert(self, text: str) -> bool:
            raise RuntimeError("boom")

    second = FakeInserter(True)
    assert InserterChain([Exploding(), second], bus).insert("hi") is True
    bus.stop()
    assert second.calls == ["hi"]


def test_total_failure_keeps_text_in_clipboard_and_notifies(monkeypatch):
    bus = make_bus()
    copied = []
    monkeypatch.setattr(chain_module.pyperclip, "copy", copied.append)
    failed_events = []
    bus.subscribe(InsertionFailed, failed_events.append)
    result = InserterChain([FakeInserter(False), FakeInserter(False)], bus).insert("precious")
    bus.wait_idle()
    bus.stop()
    assert result is False
    assert copied == ["precious"]
    assert failed_events == [InsertionFailed(text="precious")]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_inserter_chain.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.automation.chain'`.

- [ ] **Step 3: Implement the inserters**

`whispr/automation/base.py`:

```python
from typing import Protocol


class Inserter(Protocol):
    name: str

    def insert(self, text: str) -> bool:
        """Deliver text into the focused application. True if it (apparently) landed."""
        ...
```

`whispr/automation/clipboard.py`:

```python
import time

import keyboard
import pyperclip


class ClipboardPasteInserter:
    """Copy text, send ctrl+v, then restore the previous clipboard text.

    Restore is text-only: non-text clipboard content (images, files) is not
    preserved. Failure detection is exception-based only; spike 1 findings
    govern whether this is treated as reliable per target app.
    """

    name = "clipboard"

    def __init__(self, paste_settle_s: float = 0.3) -> None:
        self._settle = paste_settle_s

    def insert(self, text: str) -> bool:
        try:
            previous = pyperclip.paste()
            pyperclip.copy(text)
            keyboard.send("ctrl+v")
            time.sleep(self._settle)
            pyperclip.copy(previous)
            return True
        except Exception:  # noqa: BLE001 - any failure means try the next strategy
            return False
```

`whispr/automation/sendinput.py` (the exact code validated in spike 1):

```python
import ctypes
import ctypes.wintypes as wintypes

KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_KEYUP = 0x0002
INPUT_KEYBOARD = 1


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUTUNION)]


def send_unicode(text: str) -> bool:
    """Inject text as unicode keystrokes via SendInput. True if every event landed."""
    data = text.encode("utf-16-le")
    units = [data[i] | (data[i + 1] << 8) for i in range(0, len(data), 2)]
    inputs: list[_INPUT] = []
    for unit in units:
        for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
            inputs.append(
                _INPUT(INPUT_KEYBOARD, _INPUTUNION(ki=_KEYBDINPUT(0, unit, flags, 0, None)))
            )
    array = (_INPUT * len(inputs))(*inputs)
    sent = ctypes.windll.user32.SendInput(len(array), array, ctypes.sizeof(_INPUT))
    return sent == len(array)


class SendInputInserter:
    name = "sendinput"

    def insert(self, text: str) -> bool:
        return send_unicode(text)
```

`whispr/automation/chain.py`:

```python
import logging

import pyperclip

from whispr.automation.base import Inserter
from whispr.events.bus import EventBus
from whispr.events.types import InsertionFailed

logger = logging.getLogger(__name__)


class InserterChain:
    """Tries strategies in order. Never silently loses text: on total failure
    the text is left in the clipboard and InsertionFailed is published."""

    def __init__(self, inserters: list[Inserter], bus: EventBus) -> None:
        self._inserters = inserters
        self._bus = bus

    def insert(self, text: str) -> bool:
        for inserter in self._inserters:
            try:
                if inserter.insert(text):
                    logger.debug("inserted via %s", inserter.name)
                    return True
                logger.warning("inserter %s reported failure", inserter.name)
            except Exception:  # noqa: BLE001 - a broken strategy must not lose the text
                logger.exception("inserter %s raised", inserter.name)
        pyperclip.copy(text)
        self._bus.publish(InsertionFailed(text=text))
        return False
```

- [ ] **Step 4: Run tests, then manual smoke**

Run: `uv run pytest tests/unit/test_inserter_chain.py -v`
Expected: 4 passed.

Manual smoke: `uv run python -c "import time; time.sleep(3); from whispr.automation.sendinput import SendInputInserter; SendInputInserter().insert('sendinput smoke test')"` and click into Notepad during the 3 seconds.
Expected: the text appears in Notepad.

- [ ] **Step 5: Commit**

```powershell
git add whispr/automation/ tests/fakes.py tests/unit/test_inserter_chain.py
git commit -m "feat: clipboard and sendinput inserters with never-lose-text chain"
```

---

### Task 13: Hotkey listener

**Files:**
- Create: `whispr/hotkey.py`
- Test: `tests/unit/test_hotkey.py`

**Interfaces:**
- Consumes: `EventBus`, `RecordStarted`, `RecordStopped` from Task 6; `HotkeyMode` from Task 5.
- Produces: `HotkeyListener(bus: EventBus, key: str, mode: HotkeyMode)` with `start() -> None` (raises `ValueError` for an unknown key name), `stop() -> None`, and hook methods `_on_press(event) -> None` / `_on_release(event) -> None`. Task 16 consumes it.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_hotkey.py`:

```python
import pytest

from whispr.config.schema import HotkeyMode
from whispr.events.bus import EventBus
from whispr.events.types import RecordStarted, RecordStopped
from whispr.hotkey import HotkeyListener


def collect(bus: EventBus) -> list:
    got = []
    bus.subscribe(RecordStarted, got.append)
    bus.subscribe(RecordStopped, got.append)
    return got


def test_hold_mode_press_release_cycle():
    bus = EventBus()
    bus.start()
    got = collect(bus)
    listener = HotkeyListener(bus, "f8", HotkeyMode.HOLD)
    listener._on_press(None)
    listener._on_press(None)  # OS auto-repeat must be ignored
    listener._on_release(None)
    bus.wait_idle()
    bus.stop()
    assert got == [RecordStarted(), RecordStopped()]


def test_hold_mode_release_without_press_is_ignored():
    bus = EventBus()
    bus.start()
    got = collect(bus)
    listener = HotkeyListener(bus, "f8", HotkeyMode.HOLD)
    listener._on_release(None)
    bus.wait_idle()
    bus.stop()
    assert got == []


def test_toggle_mode_alternates():
    bus = EventBus()
    bus.start()
    got = collect(bus)
    listener = HotkeyListener(bus, "f8", HotkeyMode.TOGGLE)
    listener._on_press(None)
    listener._on_release(None)  # release is a no-op in toggle mode
    listener._on_press(None)
    bus.wait_idle()
    bus.stop()
    assert got == [RecordStarted(), RecordStopped()]


def test_toggle_mode_ignores_autorepeat_while_held():
    bus = EventBus()
    bus.start()
    got = collect(bus)
    listener = HotkeyListener(bus, "f8", HotkeyMode.TOGGLE)
    listener._on_press(None)
    listener._on_press(None)  # auto-repeat before release: no toggle
    listener._on_release(None)
    bus.wait_idle()
    bus.stop()
    assert got == [RecordStarted()]


def test_start_rejects_unknown_key():
    bus = EventBus()
    listener = HotkeyListener(bus, "not-a-real-key-xyz", HotkeyMode.HOLD)
    with pytest.raises(ValueError):
        listener.start()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_hotkey.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.hotkey'`.

- [ ] **Step 3: Implement the listener**

`whispr/hotkey.py`:

```python
import logging

import keyboard

from whispr.config.schema import HotkeyMode
from whispr.events.bus import EventBus
from whispr.events.types import RecordStarted, RecordStopped

logger = logging.getLogger(__name__)


class HotkeyListener:
    """Global hotkey via the keyboard library. The `keyboard` package hooks all
    keyboards system-wide (no OS hotkey registration, so no registration
    conflicts); an unknown key name is the startup-validation failure mode."""

    def __init__(self, bus: EventBus, key: str, mode: HotkeyMode) -> None:
        self._bus = bus
        self._key = key
        self._mode = mode
        self._down = False
        self._toggled_on = False
        self._handles: list = []

    def start(self) -> None:
        try:
            keyboard.key_to_scan_codes(self._key)
        except ValueError as exc:
            raise ValueError(
                f"unknown hotkey {self._key!r}; fix the 'hotkey' value in your config"
            ) from exc
        self._handles = [
            keyboard.on_press_key(self._key, self._on_press),
            keyboard.on_release_key(self._key, self._on_release),
        ]
        logger.info("hotkey %s registered in %s mode", self._key, self._mode.value)

    def stop(self) -> None:
        for handle in self._handles:
            keyboard.unhook(handle)
        self._handles = []

    def _on_press(self, event) -> None:
        if self._down:  # OS auto-repeat
            return
        self._down = True
        if self._mode is HotkeyMode.HOLD:
            self._bus.publish(RecordStarted())
        else:
            self._toggled_on = not self._toggled_on
            self._bus.publish(RecordStarted() if self._toggled_on else RecordStopped())

    def _on_release(self, event) -> None:
        if not self._down:
            return
        self._down = False
        if self._mode is HotkeyMode.HOLD:
            self._bus.publish(RecordStopped())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_hotkey.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add whispr/hotkey.py tests/unit/test_hotkey.py
git commit -m "feat: hold and toggle hotkey listener with auto-repeat guard"
```

---

### Task 14: Sound cues

**Files:**
- Create: `whispr/ui/sounds.py`
- Modify: `tests/fakes.py` (add `FakeSounds`)
- Test: `tests/unit/test_sounds.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `SoundPlayer(enabled: bool = True)` with `start_cue()`, `stop_cue()`, `empty_cue()`, `error_cue()` (all `-> None`, non-blocking); `FakeSounds()` in `tests/fakes.py` recording cue names in `.calls`. Tasks 15 and 16 consume these.

- [ ] **Step 1: Write the failing tests and the fake**

Append to `tests/fakes.py`:

```python
class FakeSounds:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def start_cue(self) -> None:
        self.calls.append("start")

    def stop_cue(self) -> None:
        self.calls.append("stop")

    def empty_cue(self) -> None:
        self.calls.append("empty")

    def error_cue(self) -> None:
        self.calls.append("error")
```

`tests/unit/test_sounds.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_sounds.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.ui.sounds'`.

- [ ] **Step 3: Implement the player**

`whispr/ui/sounds.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/test_sounds.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```powershell
git add whispr/ui/sounds.py tests/fakes.py tests/unit/test_sounds.py
git commit -m "feat: beep sound cues for state feedback"
```

---

### Task 15: Pipeline

**Files:**
- Create: `whispr/pipeline.py`
- Modify: `tests/fakes.py` (add `FakeVad`)
- Test: `tests/unit/test_pipeline.py`

**Interfaces:**
- Consumes: everything from Tasks 6-14: `EventBus`, `StateMachine`, `AppState`, all events, `AudioCapture`/`FakeCapture`, `Vad`, `SttEngine`/`FakeStt`, `format_transcript`, `InserterChain`/`FakeInserter`, `SoundPlayer`/`FakeSounds`.
- Produces: `DictationPipeline(bus, state, capture, vad, stt, inserter, sounds, sample_rate: int = 16000)` which subscribes itself to `RecordStarted`, `RecordStopped`, `DeviceLost` in `__init__`. `inserter` here is anything with `insert(text) -> bool` (the chain). Task 16 consumes it. **Decision checkpoint dependency: this task implements transcribe-on-stop for both hotkey modes; if spike 2 decided otherwise, add the chunked-transcription task first.**

- [ ] **Step 1: Write the failing tests and the last fake**

Append to `tests/fakes.py`:

```python
class FakeVad:
    def __init__(self, passthrough: bool = True) -> None:
        self.passthrough = passthrough

    def trim(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        return audio if self.passthrough else np.empty(0, dtype=np.float32)
```

`tests/unit/test_pipeline.py`:

```python
import numpy as np

from tests.fakes import FakeCapture, FakeInserter, FakeSounds, FakeStt, FakeVad
from whispr.events.bus import EventBus
from whispr.events.types import AppState, DeviceLost, RecordStarted, RecordStopped
from whispr.pipeline import DictationPipeline
from whispr.state import StateMachine

AUDIO = np.ones(16000, dtype=np.float32)


def make_pipeline(
    stt_text: str = "hello world",
    vad_passthrough: bool = True,
    insert_ok: bool = True,
):
    bus = EventBus()
    bus.start()
    state = StateMachine(bus)
    capture = FakeCapture(AUDIO)
    inserter = FakeInserter(insert_ok)
    sounds = FakeSounds()
    DictationPipeline(
        bus=bus,
        state=state,
        capture=capture,
        vad=FakeVad(vad_passthrough),
        stt=FakeStt(stt_text),
        inserter=inserter,
        sounds=sounds,
    )
    return bus, state, capture, inserter, sounds


def run_cycle(bus: EventBus) -> None:
    bus.publish(RecordStarted())
    bus.publish(RecordStopped())
    bus.wait_idle()


def test_happy_path_inserts_formatted_text():
    bus, state, capture, inserter, sounds = make_pipeline(stt_text="  hello   world ")
    run_cycle(bus)
    bus.stop()
    assert inserter.calls == ["Hello world"]
    assert state.state is AppState.IDLE
    assert capture.started == 1 and capture.stopped == 1
    assert sounds.calls == ["start", "stop"]


def test_record_started_ignored_when_not_idle():
    bus, state, capture, inserter, sounds = make_pipeline()
    bus.publish(RecordStarted())
    bus.publish(RecordStarted())  # second press while already recording
    bus.publish(RecordStopped())
    bus.wait_idle()
    bus.stop()
    assert capture.started == 1
    assert inserter.calls == ["Hello world"]


def test_stop_without_start_is_ignored():
    bus, state, capture, inserter, sounds = make_pipeline()
    bus.publish(RecordStopped())
    bus.wait_idle()
    bus.stop()
    assert capture.stopped == 0
    assert inserter.calls == []
    assert state.state is AppState.IDLE


def test_no_speech_plays_empty_cue_and_inserts_nothing():
    bus, state, capture, inserter, sounds = make_pipeline(vad_passthrough=False)
    run_cycle(bus)
    bus.stop()
    assert inserter.calls == []
    assert "empty" in sounds.calls
    assert state.state is AppState.IDLE


def test_insertion_failure_plays_error_and_returns_to_idle():
    bus, state, capture, inserter, sounds = make_pipeline(insert_ok=False)
    run_cycle(bus)
    bus.stop()
    assert "error" in sounds.calls
    assert state.state is AppState.IDLE  # chain already preserved the text


def test_device_lost_enters_error_and_next_press_recovers():
    bus, state, capture, inserter, sounds = make_pipeline()
    bus.publish(DeviceLost(detail="gone"))
    bus.wait_idle()
    assert state.state is AppState.ERROR
    assert "error" in sounds.calls
    run_cycle(bus)
    bus.stop()
    assert state.state is AppState.IDLE
    assert inserter.calls == ["Hello world"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/test_pipeline.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'whispr.pipeline'`.

- [ ] **Step 3: Implement the pipeline**

`whispr/pipeline.py`:

```python
import logging
from time import perf_counter

from whispr.audio.base import AudioCapture
from whispr.events.bus import EventBus
from whispr.events.types import AppState, DeviceLost, RecordStarted, RecordStopped
from whispr.state import StateMachine
from whispr.transcription.base import SttEngine
from whispr.transcription.formatter import format_transcript
from whispr.vad.base import Vad

logger = logging.getLogger(__name__)


class DictationPipeline:
    """Wires the hot path: record -> VAD -> STT -> format -> insert.

    Handlers run on the bus dispatcher thread, which serves as the STT worker
    thread; publishers (hotkey hooks, audio callback) never block on this work.
    """

    def __init__(
        self,
        bus: EventBus,
        state: StateMachine,
        capture: AudioCapture,
        vad: Vad,
        stt: SttEngine,
        inserter,  # anything with insert(text: str) -> bool, normally InserterChain
        sounds,  # anything with the SoundPlayer cue methods
        sample_rate: int = 16000,
    ) -> None:
        self._state = state
        self._capture = capture
        self._vad = vad
        self._stt = stt
        self._inserter = inserter
        self._sounds = sounds
        self._sample_rate = sample_rate
        bus.subscribe(RecordStarted, self._on_record_started)
        bus.subscribe(RecordStopped, self._on_record_stopped)
        bus.subscribe(DeviceLost, self._on_device_lost)

    def _on_record_started(self, event: RecordStarted) -> None:
        if self._state.state is AppState.ERROR:
            self._state.transition_to(AppState.IDLE)  # recover on next use
        if self._state.state is not AppState.IDLE:
            logger.debug("RecordStarted ignored in state %s", self._state.state.name)
            return
        self._state.transition_to(AppState.RECORDING)
        self._sounds.start_cue()
        try:
            self._capture.start()
        except Exception:  # noqa: BLE001 - capture publishes DeviceLost itself
            logger.exception("capture failed to start")

    def _on_record_stopped(self, event: RecordStopped) -> None:
        if self._state.state is not AppState.RECORDING:
            logger.debug("RecordStopped ignored in state %s", self._state.state.name)
            return
        self._sounds.stop_cue()
        t0 = perf_counter()
        audio = self._capture.stop()
        self._state.transition_to(AppState.TRANSCRIBING)

        speech = self._vad.trim(audio, self._sample_rate)
        t_vad = perf_counter()
        if speech.size == 0:
            self._sounds.empty_cue()
            self._state.transition_to(AppState.IDLE)
            logger.info("no speech detected in %.1fs of audio", audio.size / self._sample_rate)
            return

        result = self._stt.transcribe(speech)
        text = format_transcript(result.text)
        t_stt = perf_counter()
        if not text:
            self._sounds.empty_cue()
            self._state.transition_to(AppState.IDLE)
            return

        self._state.transition_to(AppState.INSERTING)
        ok = self._inserter.insert(text)
        if not ok:
            self._sounds.error_cue()  # chain has preserved the text in the clipboard
        self._state.transition_to(AppState.IDLE)
        t_end = perf_counter()
        logger.info(
            "dictation audio=%.1fs vad=%.3fs stt=%.3fs insert=%.3fs total=%.3fs chars=%d",
            audio.size / self._sample_rate,
            t_vad - t0,
            t_stt - t_vad,
            t_end - t_stt,
            t_end - t0,
            len(text),
        )

    def _on_device_lost(self, event: DeviceLost) -> None:
        logger.error("audio device lost: %s", event.detail)
        self._sounds.error_cue()
        if self._state.state is not AppState.ERROR:
            self._state.transition_to(AppState.ERROR)
```

- [ ] **Step 4: Run the full unit suite**

Run: `uv run pytest -v`
Expected: all unit tests pass (integration tests deselected by the default marker filter).

- [ ] **Step 5: Add the real-pipeline integration test**

`tests/integration/test_pipeline_real.py`:

```python
import pytest

from tests.conftest import load_fixture
from tests.fakes import FakeCapture, FakeInserter, FakeSounds
from whispr.config.schema import SttConfig
from whispr.events.bus import EventBus
from whispr.events.types import AppState, RecordStarted, RecordStopped
from whispr.pipeline import DictationPipeline
from whispr.state import StateMachine
from whispr.transcription.faster_whisper_engine import FasterWhisperEngine
from whispr.vad.silero import SileroVad


@pytest.mark.integration
def test_fixture_audio_flows_through_real_vad_and_stt():
    bus = EventBus()
    bus.start()
    state = StateMachine(bus)
    inserter = FakeInserter(True)
    DictationPipeline(
        bus=bus,
        state=state,
        capture=FakeCapture(load_fixture()),
        vad=SileroVad(),
        stt=FasterWhisperEngine(SttConfig()),
        inserter=inserter,
        sounds=FakeSounds(),
    )
    bus.publish(RecordStarted())
    bus.publish(RecordStopped())
    bus.wait_idle()
    bus.stop()
    assert len(inserter.calls) == 1
    assert "hello world" in inserter.calls[0].lower()
    assert state.state is AppState.IDLE
```

Run: `uv run pytest tests/integration/test_pipeline_real.py -m integration -v`
Expected: 1 passed.

- [ ] **Step 6: Commit**

```powershell
git add whispr/pipeline.py tests/fakes.py tests/unit/test_pipeline.py tests/integration/test_pipeline_real.py
git commit -m "feat: dictation pipeline wiring hot path with latency logging"
```

---

### Task 16: Tray app and main entry point

**Files:**
- Create: `whispr/ui/tray.py`, `main.py`
- Test: manual (GUI and hardware; the pieces underneath are already unit-tested)

**Interfaces:**
- Consumes: everything produced so far, plus `InsertionFailed` and `StateChanged` from Task 6.
- Produces: `TrayApp(bus: EventBus)` with `run() -> None` (blocks the main thread until Quit) ; `main.py` runnable via `uv run python main.py [--config configs/default.yaml]`. Tasks 18 and 19 consume the running app.

- [ ] **Step 1: Implement the tray app**

`whispr/ui/tray.py`:

```python
import logging

import pystray
from PIL import Image, ImageDraw

from whispr.events.bus import EventBus
from whispr.events.types import AppState, InsertionFailed, StateChanged

logger = logging.getLogger(__name__)

_STATE_COLORS: dict[AppState, str] = {
    AppState.IDLE: "#808080",
    AppState.RECORDING: "#e0342f",
    AppState.TRANSCRIBING: "#e8a13c",
    AppState.INSERTING: "#3c8fe8",
    AppState.ERROR: "#000000",
}


def _dot(color: str) -> Image.Image:
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((8, 8, 56, 56), fill=color)
    return image


class TrayApp:
    """Tray icon reflecting app state; notifies when text falls back to the clipboard."""

    def __init__(self, bus: EventBus) -> None:
        self._icon = pystray.Icon(
            "whispr",
            _dot(_STATE_COLORS[AppState.IDLE]),
            "Whispr: idle",
            menu=pystray.Menu(pystray.MenuItem("Quit", self._on_quit)),
        )
        bus.subscribe(StateChanged, self._on_state_changed)
        bus.subscribe(InsertionFailed, self._on_insertion_failed)

    def run(self) -> None:
        self._icon.run()  # blocks until Quit

    def _on_state_changed(self, event: StateChanged) -> None:
        self._icon.icon = _dot(_STATE_COLORS[event.new])
        self._icon.title = f"Whispr: {event.new.name.lower()}"

    def _on_insertion_failed(self, event: InsertionFailed) -> None:
        self._icon.notify("Could not insert text. It is in your clipboard.", "Whispr")

    def _on_quit(self) -> None:
        logger.info("quit requested from tray")
        self._icon.stop()
```

- [ ] **Step 2: Implement main.py**

`main.py`:

```python
"""Whispr entry point: uv run python main.py [--config configs/default.yaml]"""

import argparse
import logging
from pathlib import Path

from whispr.audio.capture import SoundDeviceCapture
from whispr.automation.chain import InserterChain
from whispr.automation.clipboard import ClipboardPasteInserter
from whispr.automation.sendinput import SendInputInserter
from whispr.config.loader import load_config
from whispr.config.schema import WhisprConfig
from whispr.events.bus import EventBus
from whispr.hotkey import HotkeyListener
from whispr.logging_setup import setup_logging
from whispr.pipeline import DictationPipeline
from whispr.state import StateMachine
from whispr.transcription.faster_whisper_engine import FasterWhisperEngine
from whispr.ui.sounds import SoundPlayer
from whispr.ui.tray import TrayApp
from whispr.vad.silero import SileroVad

logger = logging.getLogger(__name__)


def build_inserter_chain(cfg: WhisprConfig, bus: EventBus) -> InserterChain:
    registry = {
        "clipboard": lambda: ClipboardPasteInserter(cfg.insertion.paste_settle_s),
        "sendinput": SendInputInserter,
    }
    inserters = []
    for name in cfg.insertion.strategy_order:
        if name not in registry:
            raise ValueError(
                f"unknown insertion strategy {name!r}; valid: {sorted(registry)}"
            )
        inserters.append(registry[name]())
    return InserterChain(inserters, bus)


def main() -> None:
    parser = argparse.ArgumentParser(description="Whispr: local push-to-talk dictation")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config.exists() else WhisprConfig()
    setup_logging(cfg.log_level)
    if not args.config.exists():
        logger.warning("config %s not found; using built-in defaults", args.config)

    bus = EventBus()
    bus.start()
    state = StateMachine(bus)
    sounds = SoundPlayer(enabled=cfg.sounds.enabled)

    logger.info("loading STT model (first run downloads it)...")
    stt = FasterWhisperEngine(cfg.stt)
    logger.info("STT ready on %s", stt.device)

    DictationPipeline(
        bus=bus,
        state=state,
        capture=SoundDeviceCapture(bus, cfg.audio.device, cfg.audio.sample_rate),
        vad=SileroVad(),
        stt=stt,
        inserter=build_inserter_chain(cfg, bus),
        sounds=sounds,
        sample_rate=cfg.audio.sample_rate,
    )

    hotkey = HotkeyListener(bus, cfg.hotkey, cfg.mode)
    hotkey.start()
    tray = TrayApp(bus)
    logger.info("ready: %s mode on %r", cfg.mode.value, cfg.hotkey)
    try:
        tray.run()
    except KeyboardInterrupt:
        pass
    finally:
        hotkey.stop()
        bus.stop(timeout=10.0)  # drains an in-flight transcription
        logging.shutdown()


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Manual end-to-end test**

Run: `uv run python main.py`
Procedure:
1. Tray icon appears gray. Hold F8: icon turns red, start beep. Speak. Release: stop beep, icon passes through orange/blue, text lands in Notepad, icon returns to gray.
2. Check `logs/whispr.log` for the `dictation ... total=...s` line.
3. Edit `configs/default.yaml` to `mode: toggle`, restart, press F8 once to start, once to stop; text lands.
4. Restore `mode: hold`. Quit from the tray menu; process exits cleanly.

Expected: all four steps behave as described.

- [ ] **Step 4: Run the full suite once more**

Run: `uv run pytest -v`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```powershell
git add whispr/ui/tray.py main.py
git commit -m "feat: tray app and main entry point wiring the full hot path"
```

---

### Task 17: Shutdown drain and startup validation tests

**Files:**
- Test: `tests/unit/test_shutdown.py`

**Interfaces:**
- Consumes: `EventBus` (Task 6), pipeline fakes (Tasks 10-15), `build_inserter_chain` and config from `main.py` (Task 16).
- Produces: regression coverage for the two remaining spec error-handling behaviors: graceful drain of in-flight work, and readable startup failures for bad config values.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_shutdown.py`:

```python
import time

import numpy as np
import pytest

from main import build_inserter_chain
from tests.fakes import FakeCapture, FakeInserter, FakeSounds, FakeVad
from whispr.config.schema import WhisprConfig
from whispr.events.bus import EventBus
from whispr.events.types import RecordStarted, RecordStopped
from whispr.pipeline import DictationPipeline
from whispr.state import StateMachine
from whispr.transcription.base import TranscriptionResult


class SlowStt:
    """Simulates a transcription still running when shutdown starts."""

    def transcribe(self, audio: np.ndarray) -> TranscriptionResult:
        time.sleep(0.5)
        return TranscriptionResult(text="slow result", audio_s=1.0, elapsed_s=0.5)


def test_stop_drains_in_flight_transcription():
    bus = EventBus()
    bus.start()
    state = StateMachine(bus)
    inserter = FakeInserter(True)
    DictationPipeline(
        bus=bus,
        state=state,
        capture=FakeCapture(np.ones(16000, dtype=np.float32)),
        vad=FakeVad(),
        stt=SlowStt(),
        inserter=inserter,
        sounds=FakeSounds(),
    )
    bus.publish(RecordStarted())
    bus.publish(RecordStopped())
    bus.stop(timeout=5.0)  # must wait for the slow transcription, not abandon it
    assert inserter.calls == ["Slow result"]


def test_unknown_insertion_strategy_is_a_readable_startup_error():
    cfg = WhisprConfig()
    cfg.insertion.strategy_order = ["clipboard", "teleport"]
    bus = EventBus()
    with pytest.raises(ValueError, match="teleport"):
        build_inserter_chain(cfg, bus)
```

- [ ] **Step 2: Run tests to verify current behavior**

Run: `uv run pytest tests/unit/test_shutdown.py -v`
Expected: both PASS immediately (the bus stop sentinel queues behind the in-flight event, and `build_inserter_chain` already validates). If either fails, the implementation from Task 6 or 16 has a real bug: fix it there, not in the test.

- [ ] **Step 3: Commit**

```powershell
git add tests/unit/test_shutdown.py
git commit -m "test: shutdown drain and startup validation coverage"
```

---

### Task 18: Latency benchmark script

**Files:**
- Create: `scripts/benchmark.py`
- Create: `docs/benchmarks.md` (results recorded manually)

**Interfaces:**
- Consumes: `SileroVad`, `FasterWhisperEngine`, `format_transcript`, `SttConfig`, the WAV fixture.
- Produces: `uv run python scripts/benchmark.py --device {auto,cuda,cpu} --runs 20`, exit code 0 when the median meets the budget, 1 when it does not. Task 19's acceptance run consumes it.

- [ ] **Step 1: Write the benchmark script**

`scripts/benchmark.py`:

```python
"""Latency benchmark: VAD + STT + format over the fixture, against spec budgets.

Budgets (median, spec 2026-07-09): cuda < 0.8s, cpu < 1.5s. Insertion adds
roughly 30-60ms (clipboard set + ctrl+v) and is excluded here; the paste_settle
delay happens after the text is already visible so it does not count.
"""

import argparse
import statistics
import sys
from time import perf_counter

sys.path.insert(0, ".")  # allow running from repo root without installing

from tests.conftest import load_fixture  # noqa: E402
from whispr.config.schema import SttConfig  # noqa: E402
from whispr.transcription.faster_whisper_engine import FasterWhisperEngine  # noqa: E402
from whispr.transcription.formatter import format_transcript  # noqa: E402
from whispr.vad.silero import SileroVad  # noqa: E402

BUDGETS = {"cuda": 0.8, "cpu": 1.5}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    audio = load_fixture()
    vad = SileroVad()
    engine = FasterWhisperEngine(SttConfig(device=args.device))
    print(f"device resolved to {engine.device}; audio {audio.size / 16000:.1f}s; warming up...")
    engine.transcribe(audio)  # warmup run excluded from stats

    vad_times, stt_times, totals = [], [], []
    for i in range(args.runs):
        t0 = perf_counter()
        speech = vad.trim(audio, 16000)
        t1 = perf_counter()
        result = engine.transcribe(speech)
        text = format_transcript(result.text)
        t2 = perf_counter()
        vad_times.append(t1 - t0)
        stt_times.append(t2 - t1)
        totals.append(t2 - t0)
        print(f"  run {i + 1:2d}: vad={t1 - t0:.3f}s stt={t2 - t1:.3f}s total={t2 - t0:.3f}s")

    def stats(values: list[float]) -> str:
        return (
            f"p50={statistics.median(values):.3f}s "
            f"p90={sorted(values)[int(len(values) * 0.9) - 1]:.3f}s max={max(values):.3f}s"
        )

    print(f"\nvad   {stats(vad_times)}")
    print(f"stt   {stats(stt_times)}")
    print(f"total {stats(totals)}")
    print(f"text: {text!r}")

    budget = BUDGETS[engine.device]
    median = statistics.median(totals)
    ok = median < budget
    print(f"\nbudget ({engine.device}): median {median:.3f}s vs {budget}s -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run on both profiles and record results**

Run: `uv run python scripts/benchmark.py --device cuda --runs 20`
Expected: PASS with median well under 0.8 s on the RTX 3070.

Run: `uv run python scripts/benchmark.py --device cpu --runs 20`
Expected: PASS with median under 1.5 s using `small.en`.

Create `docs/benchmarks.md` and paste both outputs under headings `## cuda (RTX 3070)` and `## cpu (forced)` with the date. If either FAILS, that is an acceptance blocker: try `distil-small.en` (CPU) or investigate before proceeding, and record what changed.

- [ ] **Step 3: Commit**

```powershell
git add scripts/benchmark.py docs/benchmarks.md
git commit -m "feat: latency benchmark script with budget gate and first results"
```

---

### Task 19: Installation guide, README, and acceptance run

**Files:**
- Create: `docs/INSTALL.md`, `README.md`

**Interfaces:**
- Consumes: the complete working app.
- Produces: Phase 1 sign-off against the spec's acceptance criteria.

- [ ] **Step 1: Write the installation guide**

`docs/INSTALL.md`:

```markdown
# Installing Whispr (Windows)

## Prerequisites

1. **Python 3.12+ via uv.** Install uv from https://docs.astral.sh/uv/ then:
   `uv python install 3.12`
2. **NVIDIA GPU path (optional but recommended).** ctranslate2 (inside
   faster-whisper) bundles cuDNN 9 but needs the CUDA 12 cuBLAS and CUDA
   runtime DLLs at inference time. These install via the `cuda` optional
   extra (see below): `uv sync --extra cuda`. You need a current NVIDIA
   driver, but no system-wide CUDA toolkit install. Without the extra,
   Whispr runs on CPU.
3. **Visual C++ Runtime.** Usually present; if imports fail with DLL errors,
   install the latest VC++ Redistributable (x64) from Microsoft.
4. **Microphone permission.** Settings > Privacy & security > Microphone:
   enable "Let desktop apps access your microphone".

## Install and run

    git clone https://github.com/fginocuevas/supah-whispr.git
    cd supah-whispr
    uv sync --extra cuda   # GPU machines; use plain `uv sync` for CPU-only
    uv run python main.py

First run downloads the STT model (one-time network use). After that,
Whispr runs fully offline. Hold F8, speak, release.

## Configuration

Edit `configs/default.yaml` (hotkey, hold/toggle mode, mic device, models,
insertion strategy order, sounds, log level). Run with a different file via
`uv run python main.py --config path\to\config.yaml`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Log says "cuda unavailable ... falling back to cpu" | Install the GPU libs: `uv sync --extra cuda`, and check your NVIDIA driver. CPU mode still works without them. |
| `cublas64_12.dll is not found or cannot be loaded` at first transcription | The `cuda` extra is not installed (`uv sync --extra cuda`) or `whispr.cuda.ensure_cuda_dll_path()` did not run before faster-whisper imported. |
| No text appears but the beeps play | Target app may reject synthetic input (elevated windows need Whispr elevated too). Your text is in the clipboard: paste manually. See docs/spikes/spike-1-text-insertion.md. |
| "unknown hotkey" error at startup | Fix the `hotkey` value in the config; names follow the `keyboard` package (e.g. `f8`, `ctrl+alt+d`). |
| No audio captured / DeviceLost errors | Check the mic in Windows sound settings; set `audio.device` in config to a device index from `uv run python -c "import sounddevice; print(sounddevice.query_devices())"`. |
| Beeps but "nothing heard" cue | VAD found no speech: check the right mic is default, speak closer. |

## Verify the install

    uv run pytest                      # unit suite, no hardware needed
    uv run pytest -m integration      # real STT over the fixture
    uv run python scripts/benchmark.py --device auto
```

- [ ] **Step 2: Write the README**

`README.md`:

```markdown
# Whispr

Local, open-source push-to-talk dictation for Windows, inspired by Wispr
Flow's UX. Hold a hotkey, speak, release: clean English text appears in the
focused application. Runs fully offline after installation. No cloud, no
telemetry, no accounts.

- Install: [docs/INSTALL.md](docs/INSTALL.md)
- Project definition and roadmap: [PROJECT_SEED.md](PROJECT_SEED.md)
- Phase 1 design: [docs/superpowers/specs/2026-07-09-whispr-phase1-dictation-design.md](docs/superpowers/specs/2026-07-09-whispr-phase1-dictation-design.md)

Phase 1 ships dictation only. LLM cleanup/rewriting (local, via Ollama) and
voice commands are Phases 2 and 3; see the seed's roadmap.
```

- [ ] **Step 3: Rerun the manual insertion checklist**

Using the running app (`uv run python main.py`), dictate into each of the six targets from `docs/spikes/spike-1-text-insertion.md` and append a dated "M6 re-run" section to that doc with the results. Expected: every target either receives text or produces the clipboard-fallback notification.

- [ ] **Step 4: Acceptance run against the spec**

Verify each criterion and record the evidence in the commit message body:

1. Hold and toggle modes both dictate end to end (Task 16 Step 3 procedure).
2. `uv run python scripts/benchmark.py --device cuda` PASS; `--device cpu` PASS.
3. Six-target checklist rerun shows insert-or-notify on every row, never silence.
4. Disable Wi-Fi, dictate: works (models are cached).
5. `uv run pytest` and `uv run pytest -m integration` both pass; INSTALL.md followed from a clean `git clone` in a temp directory reaches working dictation.
6. `docs/spikes/spike-1-text-insertion.md` and `docs/spikes/spike-2-streaming-stt.md` contain filled matrices and Decision sections.

- [ ] **Step 5: Commit**

```powershell
git add docs/INSTALL.md README.md docs/spikes/
git commit -m "docs: installation guide, README, and Phase 1 acceptance evidence"
```
