"""One long-lived local Kokoro process. Only text and PCM cross the boundary."""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import httpx
import numpy as np

from dubbing.core.storage import atomic, checksum, local

ASSETS = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
HASHES = (
    "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
)
BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"


def assets():
    paths = [local(".models") / name for name in ASSETS]
    for path, expected in zip(paths, HASHES):
        if not path.is_file() or checksum(path) != expected:
            with atomic(path) as temp:
                with httpx.stream(
                    "GET", BASE + path.name, follow_redirects=True, timeout=120
                ) as response:
                    response.raise_for_status()
                    with temp.open("wb") as target:
                        for chunk in response.iter_bytes(1024 * 1024):
                            target.write(chunk)
                if checksum(temp) != expected:
                    raise RuntimeError(f"Incomplete asset {path.name}")
    return [str(path) for path in paths], HASHES


def _load(paths):
    global engine
    from kokoro_onnx import Kokoro

    engine = Kokoro(*paths)
    return engine.get_voices()


def _speak(text, voice):
    audio, rate = engine.create(
        text, voice=voice, lang="en-gb" if voice.startswith("b") else "en-us"
    )
    if rate != 24000 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Kokoro returned invalid speech.")
    active = np.flatnonzero(np.abs(audio) > 0.002)
    if not active.size:
        raise ValueError("Kokoro returned silence. Check the English text.")
    audio = audio[max(0, active[0] - 240) : active[-1] + 481]
    scale = min(1, 0.82 / np.abs(audio).max())
    return (audio * scale * 32767).astype("<i2").tobytes()


class Speech:
    def __init__(self, report):
        self.report = report
        self.pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"))

    def __enter__(self):
        start = time.monotonic()
        try:
            paths, self.signature = assets()
            self.voices = self.pool.submit(_load, paths).result()
            self.report.times["Kokoro setup"] += time.monotonic() - start
            return self
        except BaseException:
            self.pool.shutdown()
            raise

    def speak(self, text, voice):
        if voice not in self.voices or not voice.startswith(("a", "b")):
            raise ValueError(f"Choose a valid English Kokoro voice instead of {voice}.")
        return self.pool.submit(_speak, text, voice).result()

    def __exit__(self, *exc):
        self.pool.shutdown()


if __name__ == "__main__":
    os.environ["HF_HOME"] = str(local(".models/hf"))
    print(assets())
