import shutil
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from dubbing.core.records import Word
from dubbing.core.storage import Cache
from dubbing.media.export import export
from dubbing.media.ffmpeg import MediaError, extract, ffmpeg, probe, run
from dubbing.synthesis.timing import assemble, fit, write_pcm
from dubbing.transcription.phrases import build

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")


def tone(length):
    return (
        (7000 * np.sin(2 * np.pi * 400 * np.arange(length * 24) / 24000))
        .astype("<i2")
        .tobytes()
    )


def test_atempo():
    assert fit(tone(1101), 1000) is None
    # A speech clip with silent edge guards must be judged on audible duration.
    padded = bytes(480) + tone(1090) + bytes(480)
    pcm, tempo = fit(padded, 1000)
    assert len(pcm) <= 48000 and 1 < tempo <= 1.10
    for length in [1044, 1100]:
        pcm, tempo = fit(tone(length), 1000)
        assert 1 < tempo <= 1.1 and 21000 < len(pcm) // 2 <= 24000


def test_verify_without_audio(tmp_path):
    path = tmp_path / "silent.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=size=64x64:duration=1", path)
    with pytest.raises(MediaError, match="audio track"):
        probe(path)


@pytest.mark.parametrize("suffix", ["mp4", "mkv"])
def test_offset_ending_and_stream_copy(tmp_path, suffix):
    path = tmp_path / "source.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=160x90:rate=24:duration=4",
        "-itsoffset",
        "0.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=300:duration=2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        path,
    )
    media = probe(path)
    assert 450 <= media.offset_ms <= 510
    mono = extract(media, Cache(tmp_path, False, {"source_sha256": "test"}))
    with wave.open(str(mono)) as wav:
        assert wav.getparams()[:3] == (1, 2, 16000)
    lines = build([Word(500, 1500, "Hello"), Word(2500, 3500, "again")], 4000)
    for line in lines:
        line.wav_path = line.id + ".wav"
        line.status = "ready"
        line.samples = 24000
        write_pcm(tmp_path / line.wav_path, tone(1000))
    timeline = assemble(lines, 4000, tmp_path)
    with wave.open(str(timeline)) as wav:
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
        assert len(pcm) == 96000 and not pcm[:12000].any() and not pcm[-12000:].any()
        assert pcm[12001] and pcm[60001]
    output = tmp_path / ("dub." + suffix)
    report = SimpleNamespace(warn=print, log=lambda *args, **kwargs: None)
    assert export(media, timeline, output, False, report) == output
    assert probe(output, verify=True).duration_ms == 4000

    def frame_hash(file):
        return run(
            "ffmpeg", "-v", "error", "-i", file, "-map", "0:v", "-f", "hash", "-"
        )

    assert frame_hash(path) == frame_hash(output)
    with pytest.raises(FileExistsError):
        export(media, timeline, output, False, None)
