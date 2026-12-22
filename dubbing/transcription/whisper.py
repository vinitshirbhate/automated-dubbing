"""Run batched Faster-Whisper in a dedicated process, checkpointing each core."""

import os
import sys
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from dubbing.core.records import Word
from dubbing.core.storage import fingerprint, read, save
from dubbing.transcription.partitions import join, partitions


def _cuda_libraries():
    """Keep DLL search changes within the Windows ASR child process."""
    import ctypes

    directories = list((Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"))
    if directories:
        os.environ["PATH"] = os.pathsep.join(
            [*map(str, directories), os.environ["PATH"]]
        )
    handles = [os.add_dll_directory(str(path)) for path in directories]
    try:
        for name in ("cublas64_12.dll", "cudnn64_9.dll"):
            handles.append(ctypes.WinDLL(name, winmode=0))
    except OSError as exc:
        raise RuntimeError(
            f"CUDA could not load {name}. Run uv sync --extra cuda or use --device cpu."
        ) from exc
    return handles


def _load(model, device):
    global recognizer
    if device == "cuda" and os.name == "nt":
        global cuda_handles
        cuda_handles = _cuda_libraries()
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    network = WhisperModel(
        model,
        device=device,
        num_workers=1,
        compute_type="int8_float16" if device == "cuda" else "int8",
    )
    recognizer = BatchedInferencePipeline(model=network)


def _decode(path, part, language, batch, task):
    with wave.open(str(path)) as src:
        src.setpos(part.decode_start * 16)
        raw = src.readframes((part.decode_end - part.decode_start) * 16)
    audio = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    if not np.any(audio):
        return {"words": [], "language": None, "probability": 0}
    segments, info = recognizer.transcribe(
        audio,
        task=task,
        language=language,
        word_timestamps=True,
        batch_size=batch,
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        # Dense multilingual scripts can hit Whisper's token limit in 30 seconds.
        chunk_length=12 if task == "transcribe" else 30,
        no_repeat_ngram_size=6,
    )
    words = []
    for segment in segments:
        if segment.text.strip() and not segment.words:
            raise RuntimeError(
                "Missing word timestamps. Retry recognition with another model."
            )
        for word in segment.words or []:
            if word.word.strip():
                start = part.decode_start + round(word.start * 1000)
                end = part.decode_start + round(word.end * 1000)
                words.append(
                    asdict(Word(start, max(start + 1, end), word.word, part.index))
                )
    return {
        "words": words,
        "language": info.language,
        "probability": float(info.language_probability),
    }


def transcribe(path, media, args, cache, report, *, task="transcribe"):
    if task == "translate" and args.model == "large-v3-turbo":
        raise ValueError("Turbo cannot translate speech into English.")
    device = args.device
    if device == "auto":
        device = "cuda" if report.data["gpu"] else "cpu"
    model = args.model
    batch = 4
    while True:
        report.data.update(model=model, device=device, batch_size=batch)
        try:
            return recognize(
                path, media, args, cache, report, device, model, batch, task
            )
        except RuntimeError as error:
            reason = str(error).lower()
            oom = any(
                s in reason for s in ("out of memory", "out_of_memory", "alloc_failed")
            )
            if device == "cuda" and oom and batch > 1:
                batch //= 2
            elif device == "cuda" and oom and model == "large-v3-turbo":
                model, batch = "small", 4
            elif (
                args.device == "auto"
                and device == "cuda"
                and any(
                    s in reason
                    for s in (
                        "cuda",
                        "cublas",
                        "cudnn",
                        "cufft",
                        "gpu",
                        "out of memory",
                    )
                )
            ):
                device = "cpu"
            else:
                raise
            report.data["retries"] += 1
            report.warn(
                f"Recognition retry with {model}, {device}, batch {batch}. Check CUDA libraries and VRAM."
            )


def recognize(path, media, args, cache, report, device, model, batch, task):
    cores = list(partitions(path, args.partition_seconds))
    parts = []
    language = args.language or report.data.get("language")
    loaded = False
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        for part in cores:
            name = f"recognition/{task}/{part.index:05d}.json"
            key = fingerprint(
                cache.entries["speech.wav"]["sha256"],
                task,
                "chunks12-30-v1",
                model,
                device,
                batch,
                report.data["packages"]["faster-whisper"],
                language,
                asdict(part),
            )
            report.log(
                task.capitalize(),
                f"{model} {device} batch {batch} | {part.index + 1}/{len(cores)}",
            )
            if cache.valid(name, key):
                record = read(cache.folder / name)
            else:
                if not loaded:
                    begin = time.monotonic()
                    pool.submit(_load, model, device).result()
                    report.times["Whisper setup"] += time.monotonic() - begin
                    loaded = True
                begin = time.monotonic()
                record = pool.submit(
                    _decode, path, part, language, batch, task
                ).result()
                report.times[f"Whisper {task}"] += time.monotonic() - begin
                record["partition"] = asdict(part)
                save(cache.folder / name, record)
                cache.commit(name, key)
            if record["words"] and not language:
                language = record["language"]
                report.data["language_probability"] = record["probability"]
                report.log("Language", f"{language} ({record['probability']:.0%})")
                if record["probability"] < 0.8:
                    report.warn(
                        "Uncertain language. Check transcript or supply --language."
                    )
            parts.append((part, [Word(**w) for w in record["words"]]))
    report.data["language"] = language
    return join(parts, media.offset_ms, media.duration_ms)
