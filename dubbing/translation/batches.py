"""Bounded parallel translation with one main-thread checkpoint writer."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

from dubbing.core.storage import fingerprint, read, save
from dubbing.translation.gemini import SYSTEM


def target(line):
    return {"id": line.id, "text": line.source_text, "window_ms": line.window_ms}


def context(lines, start, end):
    return (
        [line.source_text for line in lines[max(0, start - 2) : start]],
        [line.source_text for line in lines[end : end + 2]],
    )


def rewrite(client, lines, index, samples):
    line = lines[index]
    request = dict(
        target(line), previous=line.english_text, measured_ms=round(samples / 24)
    )
    return client.generate([request], *context(lines, index, index + 1))[line.id]


def batches(lines, client, cache, report, corrections):
    if client is None:
        # Whisper already decoded English directly from the audio.
        for line in lines:
            line.english_text = corrections.get(line.id, line.english_text)
            if not line.english_text.strip():
                raise ValueError(
                    f"Missing English for {line.id}. Check Whisper output."
                )
        for start in range(0, len(lines), 20):
            yield lines[start : start + 20]
        return

    def submit(pool, start):
        batch = lines[start : start + 20]
        before, after = context(lines, start, start + len(batch))
        targets = list(map(target, batch))
        key = fingerprint(
            SYSTEM, client.model, cache.settings.get("model"), targets, before, after
        )
        name = f"batches/{start:05d}.json"
        future = None
        if not cache.valid(name, key):
            future = pool.submit(client.generate, targets, before, after)
        return batch, name, key, future

    with ThreadPoolExecutor(max_workers=4) as pool:
        queue = deque()
        starts = iter(range(0, len(lines), 20))
        completed = 0
        while True:
            while len(queue) < 8 and (start := next(starts, None)) is not None:
                queue.append(submit(pool, start))
            if not queue:
                break
            batch, name, key, future = queue.popleft()
            if future:
                translations = future.result()
                save(cache.folder / name, translations)
                cache.commit(name, key)
            else:
                translations = read(cache.folder / name)
            for line in batch:
                line.english_text = corrections.get(line.id, translations[line.id])
            completed += len(batch)
            report.log("Translate", f"{completed}/{len(lines)}")
            yield batch
