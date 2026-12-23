"""Run batched Faster-Whisper in a dedicated process, checkpointing each core."""

import os
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from multiprocessing import get_context

import numpy as np

from dubbing.core.cuda import load_cuda_libraries
from dubbing.core.records import Word
from dubbing.core.storage import fingerprint, read, save
from dubbing.transcription.partitions import join, partitions


def _load(model, device):
    global recognizer
    if device == "cuda" and os.name == "nt":
        global cuda_handles
        cuda_handles = load_cuda_libraries()
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    network = WhisperModel(
        model,
        device=device,
        num_workers=1,
        compute_type="int8_float16" if device == "cuda" else "int8",
    )
    recognizer = BatchedInferencePipeline(model=network)


def _ensure_model(model, device):
    global loaded_config
    if globals().get("loaded_config") != (model, device):
        if globals().get("loaded_config") is not None:
            globals().pop("recognizer", None)
            loaded_config = None
        _load(model, device)
        loaded_config = (model, device)


def whisper_worker():
    return ProcessPoolExecutor(1, mp_context=get_context("spawn"))


def _decode(path, part, language, batch, task, beam):
    with wave.open(str(path)) as src:
        src.setpos(part.decode_start * 16)
        raw = src.readframes((part.decode_end - part.decode_start) * 16)
    audio = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    if not np.any(audio):
        return {"words": [], "language": None, "probability": 0}
    recognizer.last_speech_timestamp = 0.0
    segments, info = recognizer.transcribe(
        audio,
        task=task,
        language=language,
        word_timestamps=True,
        batch_size=batch,
        beam_size=beam,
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


def transcribe(path, media, args, cache, report, *, task="transcribe", worker=None):
    if task == "translate" and args.model == "large-v3-turbo":
        raise ValueError("Turbo cannot translate speech into English.")
    device = args.device
    if device == "auto":
        device = "cuda" if report.data["gpu"] else "cpu"
    model = args.model
    batch = getattr(args, "batch_size", 4)
    beam = getattr(args, "beam_size", 5)
    while True:
        report.data.update(model=model, device=device, batch_size=batch, beam_size=beam)
        try:
            return recognize(
                path,
                media,
                args,
                cache,
                report,
                device,
                model,
                batch,
                beam,
                task,
                worker,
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


def recognize(
    path, media, args, cache, report, device, model, batch, beam, task, worker
):
    cores = list(partitions(path, args.partition_seconds))
    parts = []
    language = args.language or report.data.get("language")
    loaded = False
    with nullcontext(worker) if worker else whisper_worker() as pool:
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
                *((beam,) if beam != 5 else ()),
            )
            report.log(
                task.capitalize(),
                f"{model} {device} · part {part.index + 1}/{len(cores)}",
                completed=part.index,
                total=len(cores) if len(cores) > 1 else None,
                activity=True,
            )
            if cache.valid(name, key):
                record = read(cache.folder / name)
            else:
                if not loaded:
                    begin = time.monotonic()
                    pool.submit(_ensure_model, model, device).result()
                    report.times["Whisper setup"] += time.monotonic() - begin
                    loaded = True
                begin = time.monotonic()
                record = pool.submit(
                    _decode, path, part, language, batch, task, beam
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
        if len(cores) > 1:
            report.log(
                task.capitalize(),
                "Joining partitions",
                completed=len(cores),
                total=len(cores),
            )
    report.data["language"] = language
    return join(parts, media.offset_ms, media.duration_ms)
