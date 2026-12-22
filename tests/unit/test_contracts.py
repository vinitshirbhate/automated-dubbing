from dataclasses import replace

import pytest

from dubbing.core.records import Turn, Word
from dubbing.core.storage import local
from dubbing.media.ingest import video_id
from dubbing.synthesis.timing import fit
from dubbing.transcription.partitions import Partition, join
from dubbing.transcription.phrases import build
from dubbing.transcription.speakers import assign, voices
from dubbing.translation.gemini import validated


@pytest.mark.parametrize(
    "url",
    [
        "youtu.be/abcdefghijk",
        "https://youtube.com/playlist?list=1",
        "https://youtube.com.example.org/watch?v=abcdefghijk",
        "ftp://youtu.be/abcdefghijk",
        "https://youtube.com/watch?v=bad",
    ],
)
def test_invalid(url):
    with pytest.raises(ValueError):
        video_id(url)


def test_url():
    for link in (
        "youtu.be/abcdefghijk",
        "www.youtube.com/watch?v=abcdefghijk&list=x",
        "youtube.com/shorts/abcdefghijk",
    ):
        assert video_id("https://" + link) == "abcdefghijk"
    with pytest.raises(ValueError):
        local("../outside.mp4")


def test_seam_repetitions_and_offset():
    a = Partition(0, 0, 300000, 0, 301000)
    b = Partition(1, 300000, 600000, 299000, 600000)
    left = [Word(299510, 299800, " Go"), Word(299870, 300100, " go")]
    right = [
        Word(299510, 299800, " Go"),
        Word(299910, 300140, " go"),
        Word(300200, 300600, " now!"),
    ]
    left.append(right[-1])
    words = join([(a, left), (b, right)], 320, 600000)
    lines = build(words, 600000)
    assert len(lines) == 1 and lines[0].source_text == "Go go now!"
    assert lines[0].start_ms == 299830 and not lines[0].review_reason


def test_ambiguous_speakers_and_reuse(tmp_path):
    words = [Word(i, i + 100, " ok") for i in (0, 100, 200, 300, 400)]
    turns = [
        Turn(0, 150, "a"),
        Turn(150, 300, "b"),
        Turn(210, 230, "", True),
        Turn(300, 400, "a"),
    ]
    labeled = list(assign(words, turns))
    assert "tie" in labeled[1].review_reason
    assert "simultaneous" in labeled[2].review_reason
    assert "gap" in labeled[-1].review_reason
    lines = build(labeled, 500)
    mapping = voices(lines, tmp_path, None)
    assert mapping["a"] != mapping["b"]
    assert voices(lines[::-1], tmp_path, None) == mapping
    assert lines[0].voice == lines[2].voice


def test_windows():
    sample = Word(1000, 5500, " Nein, 42.")
    for gap, extra in [(0, 0), (100, 0), (200, 100), (600, 250)]:
        line = build([sample], 5500 + gap)[0]
        assert line.window_ms == 4500 + extra
    assert build([sample, replace(sample, start_ms=5000, end_ms=7200)], 7200)[
        0
    ].review_reason
    with pytest.raises(ValueError, match="No usable"):
        build([], 10000)


def test_translation_contract():
    def item(key, value):
        return {"id": key, "english_text": value}

    rows = [
        item("C", "   "),
        item("X", "invented"),
        item("B", " two "),
        item("A", "one"),
        item("D", "duplicate"),
        item("D", "duplicate"),
        {},
    ]
    assert validated(rows, {"A", "B", "C", "D", "E"}) == {"A": "one", "B": "two"}


def test_timing_limits():
    pcm = bytes([16, 1]) * 24000
    assert fit(pcm, 1000) == (pcm, 1)
    assert fit(pcm + pcm[:24480], 1000) is None
    with pytest.raises(ValueError):
        fit(b"", 1000)
