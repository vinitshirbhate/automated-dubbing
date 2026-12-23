"""Generate, fit, rewrite and checkpoint each independently recoverable line."""

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from dubbing.core.storage import atomic, checksum, fingerprint, jsonl, read, save
from dubbing.synthesis.timing import fit, read_pcm, write_pcm
from dubbing.translation.batches import batches, rewrite


def restore(folder, line, key):
    name = f"clips/{line.id}.wav"
    path = folder / name
    try:
        record = read(folder / f"clips/{line.id}.json", {})
    except ValueError:
        return False
    if (
        record.get("input") != key
        or not path.exists()
        or checksum(path) != record.get("sha256")
    ):
        return False
    pcm = read_pcm(path)
    if len(pcm) // 2 != record["samples"]:
        return False
    line.english_text = record["text"]
    line.attempts = record["attempts"]
    line.tempo = record["tempo"]
    line.samples = record["samples"]
    line.wav_path = name
    if not record["fits"]:
        line.flag("speech exceeds window")
    return True


def checkpoint(folder, line, key, pcm, fits):
    line.wav_path = f"clips/{line.id}.wav"
    path = folder / line.wav_path
    with atomic(path) as temp:
        write_pcm(temp, pcm)
        line.samples = len(read_pcm(temp)) // 2
    save(
        folder / f"clips/{line.id}.json",
        {
            "input": key,
            "sha256": checksum(path),
            "text": line.english_text,
            "attempts": line.attempts,
            "tempo": line.tempo,
            "samples": line.samples,
            "fits": fits,
        },
    )


def resolve(lines, index, key, pcm, future, client, speech, folder, report, manual):
    line = lines[index]
    best = pcm, line.english_text
    while True:
        line.attempts += 1
        fitted = future.result() if future else fit(pcm, line.window_ms)
        if fitted:
            pcm, line.tempo = fitted
            break
        if len(pcm) < len(best[0]):
            best = pcm, line.english_text
        if manual or client is None or line.attempts == 3:
            pcm, line.english_text = best
            line.flag("speech exceeds window")
            break
        report.data["retries"] += 1
        report.log("Shorten", f"{line.id} rewrite {line.attempts}/2")
        line.english_text = rewrite(client, lines, index, len(pcm) // 2)
        pcm = speech.speak(line.english_text, line.voice)
        future = None
    checkpoint(folder, line, key, pcm, bool(fitted))


def render(lines, client, speech, cache, report, corrections):
    pending = deque()
    index = 0
    folder = cache.folder
    reused = 0

    def finish():
        nonlocal reused
        i, key, pcm, future = pending.popleft()
        line = lines[i]
        if pcm is not None:
            resolve(
                lines,
                i,
                key,
                pcm,
                future,
                client,
                speech,
                folder,
                report,
                line.id in corrections,
            )
        else:
            reused += 1
        if line.samples < 0.45 * 24 * (line.end_ms - line.start_ms):
            line.notes.append("Check unusually short translation")
            report.warn(f"{line.id} at {line.start_ms} ms sounds short. Check meaning.")
        if not line.review_reason:
            line.status = "ready"
        report.log(
            "Speech",
            f"{i + 1}/{len(lines)} cues · {line.id} {line.status} · {reused} reused",
            completed=i + 1,
            total=len(lines),
        )

    begin = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=2) as cpu:
            for batch in batches(lines, client, cache, report, corrections):
                for line in batch:
                    key = fingerprint(
                        "pcm-fit-v2",
                        line.english_text,
                        line.source_text,
                        line.voice,
                        line.window_ms,
                        speech.signature,
                        client.model
                        if client
                        else ("whisper", cache.settings["model"]),
                        line.id in corrections,
                        report.data["packages"]["kokoro-onnx"],
                    )
                    if cache.resume and restore(folder, line, key):
                        cache.hits += 1
                        pending.append((index, key, None, None))
                    else:
                        pcm = speech.speak(line.english_text, line.voice)
                        pending.append(
                            (index, key, pcm, cpu.submit(fit, pcm, line.window_ms))
                        )
                    index += 1
                    if len(pending) >= 2:
                        finish()
                while pending:
                    finish()
    except Exception:
        for line in lines:
            if line.status == "pending":
                line.status = "failed"
                break
        raise
    finally:
        report.times["Translation and speech"] = time.monotonic() - begin
        jsonl(folder / "translations.jsonl", map(asdict, lines))
    cache.commit(
        "translations.jsonl", fingerprint([line.english_text for line in lines])
    )
    flagged = [line for line in lines if line.review_reason]
    for line in flagged:
        report.warn(f"{line.id} at {line.start_ms} ms: {line.review_reason}")
    if flagged:
        raise ValueError(
            "Export blocked. Review translations.jsonl, correct lines or speaker settings and --resume."
        )
