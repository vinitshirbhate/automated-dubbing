"""Optional full-recording diarization and persistent speaker presets."""

import json
import os
import wave
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from importlib.metadata import version
from multiprocessing import get_context

from dubbing.core.records import Turn
from dubbing.core.storage import fingerprint, jsonl, read, save

MODEL = "pyannote/speaker-diarization-community-1"
PRESETS = [
    "am_michael",
    "af_heart",
    "bf_emma",
    "bm_george",
    "af_bella",
    "am_adam",
    "af_nicole",
    "bf_alice",
    "bm_fable",
    "af_sarah",
    "am_echo",
    "am_eric",
]


def _diarize(path, offset, device):
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(MODEL, token=os.environ["HF_TOKEN"])
    if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
        pipeline.to(torch.device("cuda"))
    with wave.open(str(path)) as audio:
        raw = bytearray(audio.readframes(audio.getnframes()))
    waveform = torch.frombuffer(raw, dtype=torch.int16).float().unsqueeze(0) / 32768
    result = pipeline({"waveform": waveform, "sample_rate": 16000})
    turns = [
        Turn(round(span.start * 1000) + offset, round(span.end * 1000) + offset, label)
        for span, _, label in result.exclusive_speaker_diarization.itertracks(
            yield_label=True
        )
    ]
    for span in result.speaker_diarization.get_overlap():
        turns.append(
            Turn(
                round(span.start * 1000) + offset,
                round(span.end * 1000) + offset,
                "",
                True,
            )
        )
    return sorted(turns, key=lambda t: t.start_ms)


def diarize(path, offset, device, cache):
    name = "turns.jsonl"
    key = fingerprint(
        MODEL, version("pyannote.audio"), cache.settings["source_sha256"], offset
    )
    if cache.valid(name, key):
        return [
            Turn(**json.loads(row))
            for row in (cache.folder / name).read_text().splitlines()
        ]
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        turns = pool.submit(_diarize, path, offset, device).result()
    jsonl(cache.folder / name, map(asdict, turns))
    cache.commit(name, key)
    return turns


def assign(words, turns):
    index = 0
    for w in words:
        while index < len(turns) and turns[index].end_ms <= w.start_ms:
            index += 1
        scores = {}
        flags = [w.review_reason] if w.review_reason else []
        for j in range(index, len(turns)):
            t = turns[j]
            if t.start_ms >= w.end_ms:
                break
            shared = min(w.end_ms, t.end_ms) - max(w.start_ms, t.start_ms)
            if shared > 0:
                if t.overlap:
                    flags.append("simultaneous speakers")
                else:
                    scores[t.speaker_id] = max(shared, scores.get(t.speaker_id, 0))
        best = max(scores.values(), default=0)
        winners = [speaker for speaker, score in scores.items() if score == best]
        if len(winners) != 1:
            flags.append("speaker tie" if winners else "speaker gap")
        yield replace(
            w,
            speaker_id=winners[0] if winners else "UNKNOWN",
            review_reason="; ".join(flags),
        )


def voices(lines, folder, voice):
    path = folder / "voices.json"
    mapping = read(path, {}) if not voice else {}
    for line in lines:
        key = line.speaker_id
        if key not in mapping:
            preset = voice or next(
                (p for p in PRESETS if p not in mapping.values()), None
            )
            if not preset:
                raise ValueError(f"Assign a Kokoro voice for {key} in voices.json.")
            mapping[key] = preset
        line.voice = mapping[key]
    if not voice:
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Set distinct voices per speaker in voices.json.")
        save(path, mapping)
    return mapping
