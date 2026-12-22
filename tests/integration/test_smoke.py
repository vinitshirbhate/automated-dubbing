"""Opt in with RUN_MODEL_SMOKE=1 after fetching both model assets."""

import os
import time

import numpy as np
import pytest

from dubbing import pipeline
from dubbing.cli import configure, parser
from dubbing.core.storage import Cache, checksum, read
from dubbing.media.ffmpeg import ffmpeg, probe
from dubbing.synthesis import kokoro as speech
from dubbing.synthesis.timing import write_pcm


@pytest.mark.skipif(os.getenv("RUN_MODEL_SMOKE") != "1", reason="requires local models")
@pytest.mark.parametrize("language", ["en", "fr"])
def test_one_minute(tmp_path, monkeypatch, language):
    configure()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    speech._load(speech.assets()[0])
    if language == "fr":
        audio, rate = speech.engine.create(
            "Aujourd'hui nous allons apprendre à construire une maison en seulement trois jours.",
            voice="ff_siwis",
            lang="fr-fr",
        )
        assert rate == 24000
        raw = (np.clip(audio, -1, 1) * 26000).astype("<i2").tobytes()
    else:
        raw = speech._speak(
            "My name is Michael. Today we are going to learn how to build a house in just three days.",
            "am_michael",
        )
    write_pcm(tmp_path / "input.wav", raw)
    source = tmp_path / "input.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=256x144:rate=10:duration=60",
        "-itsoffset",
        "51",
        "-i",
        tmp_path / "input.wav",
        "-c:a",
        "aac",
        "-c:v",
        "libx264",
        source,
    )
    media = probe(source)
    assert media.offset_ms > 50000
    device = os.getenv("SMOKE_DEVICE", "cpu")
    tts_device = os.getenv("SMOKE_TTS_DEVICE", "auto")
    args = parser().parse_args(
        [
            "stub",
            "--model",
            "small",
            "--translator",
            "gemini",
            "--device",
            device,
            "--tts-device",
            tts_device,
            "--partition-seconds",
            "20",
        ]
    )
    args.output = tmp_path / "out.mp4"

    class Replay:
        model = "replay"

        def generate(self, targets, before, after):
            if language == "fr":
                assert len(targets) == 1 and "maison" in targets[0]["text"].lower()
                return {
                    targets[0][
                        "id"
                    ]: "Today we'll learn to build a house in just three days."
                }
            return {
                item["id"]: (
                    "I'm Michael. We'll learn to build a house in three days."
                    if "Michael" in item["text"] and "house" in item["text"]
                    else "I'm Michael."
                    if "Michael" in item["text"]
                    else "We'll learn to build a house in three days."
                )
                for item in targets
            }

    for resume in (False, True):
        report = pipeline.Report(time.monotonic(), resume)
        cache = Cache(tmp_path, resume, {"source_sha256": checksum(source)})
        try:
            pipeline.process(args, media, cache, report, Replay())
            assert report.data["language"] == language
            assert not report.data["warnings"]
            assert report.data["device"] == device
            if tts_device == "cuda":
                assert report.data["kokoro_provider"] == "CUDAExecutionProvider"
            assert probe(args.output, verify=True).duration_ms == 60000
            if resume:
                assert cache.hits >= 4
            args.overwrite = True
            report.data["status"] = "passed"
        finally:
            report.finish(tmp_path)
    assert len(read(tmp_path / "metrics.json")) == 2
