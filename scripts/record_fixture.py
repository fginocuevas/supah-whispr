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
