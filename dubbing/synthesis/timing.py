"""Sample-exact timing decisions and a bounded-memory PCM writer."""

import wave

import numpy as np

from dubbing.core.storage import atomic, local
from dubbing.media.ffmpeg import ffmpeg

RATE = 24000


def fit(pcm, window_ms):
    budget = window_ms * 24
    size = len(pcm) // 2
    if not size or not any(pcm):
        raise ValueError("Empty speech clip. Check the voice and translation.")
    if size <= budget:
        return pcm, 1.0
    # Kokoro retains a short quiet margin around speech. Reclaim only that
    # margin before deciding a line needs a rewrite. Keep 2 ms at both edges.
    active = np.flatnonzero(np.abs(np.frombuffer(pcm, "<i2").astype(float)) > 32)
    if size * 10 > budget * 11 and active.size:
        first = max(0, active[0] - 48)
        last = min(size, active[-1] + 49)
        pcm = pcm[first * 2 : last * 2]
        size = len(pcm) // 2
        if size <= budget:
            return pcm, 1.0
    if size * 10 > budget * 11:
        return None
    # atempo is block-based. Pad the tail, remove only silence and remeasure.
    factor = size / budget
    for tempo in dict.fromkeys((factor, min(1.10, factor + 0.01), 1.10)):
        output = ffmpeg(
            "-f",
            "s16le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            f"atempo={tempo:.9f}",
            "-f",
            "s16le",
            "pipe:1",
            data=pcm + bytes(4800),
        )
        active = np.flatnonzero(np.abs(np.frombuffer(output, "<i2").astype(float)) > 32)
        if len(active) and active[-1] < budget:
            count = min(budget, active[-1] + 241, len(output) // 2)
            return output[: count * 2], tempo
    return None


def write_pcm(path, pcm):
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", ""))
        target.writeframes(pcm)


def read_pcm(path):
    with wave.open(str(path)) as clip:
        if clip.getparams()[:3] != (1, 2, RATE):
            raise ValueError(f"Wrong clip format at {path}.")
        raw = clip.readframes(clip.getnframes())
        if not any(raw) or len(raw) != clip.getnframes() * 2:
            raise ValueError(f"Empty or truncated speech at {path}.")
        return raw


def silence(stream, samples):
    if samples < 0:
        raise ValueError(
            "Overlapping clips or audio beyond the video. Review timestamps."
        )
    while samples:
        count = min(samples, RATE)
        stream.writeframesraw(bytes(count * 2))
        samples -= count


def assemble(lines, duration, folder):
    path = folder / "timeline.wav"
    if not lines or len({line.id for line in lines}) != len(lines):
        raise ValueError("Missing or duplicate line IDs.")
    with atomic(path) as temp, wave.open(str(temp), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        position = 0
        for line in lines:
            if line.status != "ready" or line.review_reason:
                raise ValueError(f"Review {line.id} before export.")
            pcm = read_pcm(local(line.wav_path, folder))
            if len(pcm) != line.samples * 2 or line.samples > 24 * line.window_ms:
                raise ValueError(f"Invalid length for {line.id}. Resume to repair.")
            start = line.start_ms * 24
            silence(stream, start - position)
            stream.writeframesraw(pcm)
            position = start + line.samples
        silence(stream, duration * 24 - position)
    return path
