"""One long-lived local Kokoro process. Only text and PCM cross the boundary."""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import httpx
import numpy as np

from dubbing.core.cuda import load_cuda_libraries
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


def _load(paths, device="cpu"):
    global engine, phonemizers
    runtime = local(".runtime/ort-cuda")
    if device != "cpu" and (runtime / "onnxruntime").is_dir():
        sys.path.insert(0, str(runtime))
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    providers = ["CPUExecutionProvider"]
    if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            if os.name == "nt":
                global cuda_handles
                cuda_handles = load_cuda_libraries(
                    extra=runtime,
                    libraries=(
                        "cudart64_12.dll",
                        "cufft64_11.dll",
                        "cublas64_12.dll",
                        "cudnn64_9.dll",
                    ),
                )
        except RuntimeError:
            if device == "cuda":
                raise
        else:
            providers.insert(
                0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
            )
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = ort.InferenceSession(paths[0], sess_options=options, providers=providers)
    engine = Kokoro.from_session(session, paths[1])
    phonemizers = {}
    active = session.get_providers()[0]
    return engine.get_voices(), active


def _speak(text, voice):
    from phonemizer.backend import EspeakBackend

    language = "en-gb" if voice.startswith("b") else "en-us"
    if language not in phonemizers:
        phonemizers[language] = EspeakBackend(
            language, preserve_punctuation=True, with_stress=True
        )
    normalized = engine.tokenizer.normalize_text(text)
    converted = phonemizers[language].phonemize([normalized], strip=True)[0]
    phonemes = "".join(
        symbol for symbol in converted if symbol in engine.tokenizer.vocab
    ).strip()
    audio, rate = engine.create(phonemes, voice=voice, is_phonemes=True)
    if rate != 24000 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Kokoro returned invalid speech.")
    active = np.flatnonzero(np.abs(audio) > 0.002)
    if not active.size:
        raise ValueError("Kokoro returned silence. Check the English text.")
    audio = audio[max(0, active[0] - 240) : active[-1] + 481]
    scale = min(1, 0.82 / np.abs(audio).max())
    return (audio * scale * 32767).astype("<i2").tobytes()


class Speech:
    def __init__(self, report, device="auto"):
        self.report = report
        self.device = device
        self.pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"))

    def __enter__(self):
        start = time.monotonic()
        try:
            paths, self.signature = assets()
            self.voices, provider = self.pool.submit(_load, paths, self.device).result()
            if self.device == "cuda" and provider != "CUDAExecutionProvider":
                raise RuntimeError(
                    "Kokoro CUDA unavailable. See the GPU setup in README.md or choose --tts-device cpu."
                )
            self.signature = (*self.signature, provider)
            self.report.data["kokoro_provider"] = provider
            self.report.log("Kokoro", provider)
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
