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
