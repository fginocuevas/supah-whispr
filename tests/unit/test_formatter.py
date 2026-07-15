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
