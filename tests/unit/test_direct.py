"""Direct translation must stay offline and keep native words for review."""

from types import SimpleNamespace

import pytest

from dubbing.cli import parser, validate
from dubbing.core.records import Word
from dubbing.core.storage import Cache
from dubbing.synthesis.render import render
from dubbing.translation.direct import pair_lines, time_english

URL = "https://youtu.be/9kvItuiSh2I"


def test_whisper_needs_no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("dubbing.cli.shutil.which", lambda _: True)
    args = parser().parse_args([URL, "--output", "unit-test.mp4"])
    assert args.translator == "whisper" and args.model == "medium"
    assert validate(args) == "9kvItuiSh2I"
    args.model = "large-v3-turbo"
    with pytest.raises(ValueError, match="Turbo"):
        validate(args)
    args.translator = "gemini"
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        validate(args)


def test_source_alignment_preserves_each_word():
    words = [
        Word(0, 850, " एक"),
        Word(900, 1300, " दो"),
        Word(1450, 2000, " तीन"),
        Word(3200, 4200, " चार"),
    ]
    english = [
        Word(0, 600, " One,"),
        Word(1500, 2000, " two and three."),
        Word(3200, 4000, " Four."),
    ]
    lines = pair_lines(words, english, 4500)
    assert [(line.source_text, line.english_text) for line in lines] == [
        ("एक दो तीन", "One, two and three."),
        ("चार", "Four."),
    ]
    assert lines[-1].end_ms == 4200 and lines[-1].window_ms == 1200
    assert all(not line.review_reason for line in lines)


def test_dont_join_real_silence():
    words = [Word(0, 900, " Hallo,"), Word(1800, 2900, " Welt.")]
    lines = pair_lines(
        words, [Word(0, 900, " Hello,"), Word(1800, 2900, " world.")], 3000
    )
    assert len(lines) == 2


def test_fast_timing_preserves_source_pause():
    words = [
        Word(0, 700, " Hello"),
        Word(1700, 2000, " there."),
        Word(4200, 4600, " Goodbye."),
    ]
    lines = time_english(words, 6000, [(2400, 4000), (5000, 6000)])
    assert [line.english_text for line in lines] == ["Hello there.", "Goodbye."]
    assert [line.end_ms for line in lines] == [2400, 5000]
    assert all(not line.source_text for line in lines)


def test_direct_overrun_never_calls_gemini(tmp_path):
    speech = SimpleNamespace(signature="test", speak=lambda *_: bytes([1, 2]) * 48000)
    report = SimpleNamespace(
        times={},
        data={"packages": {"kokoro-onnx": "test"}},
        warn=lambda *_: None,
        log=lambda *_: None,
    )
    cache = Cache(tmp_path, False, {"model": "small"})
    lines = pair_lines([Word(0, 1000, " Bonjour")], [Word(0, 1000, " Hello")], 1000)
    with pytest.raises(ValueError, match="blocked"):
        render(lines, None, speech, cache, report, {})
    assert lines[0].attempts == 1 and lines[0].english_text == "Hello"
