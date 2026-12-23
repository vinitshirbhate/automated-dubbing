import time
from types import SimpleNamespace

import pytest

from dubbing.core.records import Word
from dubbing.core.storage import Cache
from dubbing.synthesis.render import render
from dubbing.synthesis.timing import assemble
from dubbing.transcription.phrases import build
from dubbing.translation.batches import batches


class FakeSpeech:
    signature = "kokoro-test"

    def __init__(self):
        self.calls = []

    def speak(self, text, voice):
        self.calls.append(text)
        return bytes([17, 2]) * int(24000 * (1.6 if text == "long" else 0.8))


class FakeClient:
    model = "fake"

    def generate(self, targets, before, after):
        return {item["id"]: item["text"] for item in reversed(targets)}


def report():
    return SimpleNamespace(
        log=lambda *args, **kwargs: None,
        warn=lambda *_: None,
        times={},
        data={"retries": 0, "packages": {"kokoro-onnx": "test"}},
    )


def fixture():
    return build([Word(0, 1000, " one."), Word(1600, 2600, " two")], 2700)


def test_resume_and_corruption(tmp_path):
    speech = FakeSpeech()

    def run():
        cache = Cache(tmp_path, True, {})
        lines = fixture()
        render(lines, FakeClient(), speech, cache, report(), {})
        return lines

    lines = run()
    assert speech.calls == ["one.", "two"]
    (tmp_path / lines[1].wav_path).write_bytes(b"damaged")
    run()
    assert speech.calls == ["one.", "two", "two"]
    run()
    assert len(speech.calls) == 3


def test_interrupted_synthesis(tmp_path):
    class Interrupted(FakeSpeech):
        def speak(self, text, voice):
            if text == "three":
                raise KeyboardInterrupt
            return super().speak(text, voice)

    words = [
        Word(i * 1500, i * 1500 + 1000, word)
        for i, word in enumerate(["one", "two", "three"])
    ]
    with pytest.raises(KeyboardInterrupt):
        render(
            build(words, 4200),
            FakeClient(),
            Interrupted(),
            Cache(tmp_path, False, {}),
            report(),
            {},
        )
    speech = FakeSpeech()
    render(
        build(words, 4200),
        FakeClient(),
        speech,
        Cache(tmp_path, True, {}),
        report(),
        {},
    )
    assert speech.calls == ["two", "three"]


def test_overrun_blocks_until_corrected(tmp_path):
    lines = build([Word(0, 1000, "long")], 1000)
    cache = Cache(tmp_path, True, {})
    speech = FakeSpeech()
    with pytest.raises(ValueError, match="blocked"):
        render(lines, FakeClient(), speech, cache, report(), {})
    assert lines[0].attempts == 3 and lines[0].status == "review"
    with pytest.raises(ValueError, match="Review"):
        assemble(lines, 1000, tmp_path)
    corrected = build([Word(0, 1000, "long")], 1000)
    render(corrected, FakeClient(), speech, cache, report(), {"L00001": "short"})
    assert assemble(corrected, 1000, tmp_path).exists()


def test_out_of_order(tmp_path):
    class Delayed(FakeClient):
        def generate(self, targets, before, after):
            assert len(targets) <= 20 and len(before) <= 2 and len(after) <= 2
            if targets[0]["id"] == "L00001":
                time.sleep(0.1)
            return super().generate(targets, before, after)

    lines = build([Word(i * 2000, i * 2000 + 1000, str(i)) for i in range(41)], 82000)
    batches_out = batches(lines, Delayed(), Cache(tmp_path, False, {}), report(), {})
    assert [int(line.english_text) for batch in batches_out for line in batch] == list(
        range(41)
    )
