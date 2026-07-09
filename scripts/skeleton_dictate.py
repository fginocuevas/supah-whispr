"""M0 walking skeleton: hold F8, speak, release, text pastes into the focused app."""

import argparse
import ctypes
import ctypes.wintypes as wintypes
import time

import keyboard
import numpy as np
import pyperclip
import sounddevice as sd

from whispr.cuda import ensure_cuda_dll_path

ensure_cuda_dll_path()  # must run before faster-whisper imports ctranslate2

from faster_whisper import WhisperModel  # noqa: E402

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
            if ARGS.method == "clipboard":
                paste(text)
            else:
                ok = send_unicode(text)
                if not ok:
                    print("sendinput reported partial injection")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["clipboard", "sendinput"], default="clipboard")
    ARGS = parser.parse_args()
    main()
