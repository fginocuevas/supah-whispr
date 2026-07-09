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

from whispr.cuda import ensure_cuda_dll_path

ensure_cuda_dll_path()  # must run before faster-whisper imports ctranslate2

from faster_whisper import WhisperModel  # noqa: E402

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
