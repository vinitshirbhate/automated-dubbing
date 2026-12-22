"""Recovery boundaries are independent of spoken phrase boundaries."""

import re
import wave
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Partition:
    index: int
    start: int
    end: int
    decode_start: int
    decode_end: int


def nearest_pause(src, target):
    # Look for ten consecutive low-energy 50 ms blocks within five seconds.
    begin = max(0, target - 5000)
    src.setpos(begin * 16)
    pcm = np.frombuffer(src.readframes(160000), "<i2").astype(float)
    blocks = pcm[: len(pcm) // 800 * 800].reshape(-1, 800)
    quiet = np.mean(blocks**2, axis=1) < 180**2
    centers = [
        begin + i * 50 + 250 for i in range(len(quiet) - 9) if quiet[i : i + 10].all()
    ]
    return min(centers, key=lambda t: abs(target - t), default=None)


def partitions(path, seconds):
    with wave.open(str(path)) as src:
        end = (src.getnframes() + 15) // 16
        start = left = 0
        index = 0
        while seconds and start + seconds * 1000 + 5000 < end:
            target = start + seconds * 1000
            pause = nearest_pause(src, target)
            cut = pause or target
            pad = 0 if pause else 1000
            yield Partition(index, start, cut, left, cut + pad)
            index += 1
            start, left = cut, cut - pad
        yield Partition(index, start, end, left, end)


def midpoint(word):
    return (word.start_ms + word.end_ms) / 2


def normalized(word):
    return re.sub(r"\W", "", word.text.casefold())


def reconcile(left, right, cut):
    # Match one occurrence at a time. Two adjacent identical words can both be real.
    candidates = []
    for i, a in enumerate(left):
        if a.end_ms < cut - 500:
            continue
        for j, b in enumerate(right):
            if b.start_ms > cut + 500:
                break
            shared = min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms)
            if shared > 0:
                candidates.append((shared, i, j))
    used_a, used_b = set(), set()
    for _, i, j in sorted(candidates, reverse=True):
        if i in used_a or j in used_b:
            continue
        a, b = left[i], right[j]
        used_a.add(i)
        used_b.add(j)
        if normalized(a) != normalized(b):
            left[i] = replace(a, review_reason="partition mismatch")
            right[j] = replace(b, review_reason="partition mismatch")
            if midpoint(a) >= cut > midpoint(b):
                # Neither core would own its own hypothesis. Keep a reviewable word.
                right[j] = left[i]
        elif (midpoint(a) < cut) != (midpoint(b) < cut):
            # Both decodes must agree on which core owns a jittering word.
            left[i] = right[j] = a if midpoint(a) < cut else b
    extra_left, extra_right = [], []
    for words, used in ((left, used_a), (right, used_b)):
        for i, w in enumerate(words):
            if i not in used and abs(midpoint(w) - cut) < 500:
                words[i] = replace(w, review_reason="unmatched partition word")
                if words is left and midpoint(w) >= cut:
                    extra_right.append(words[i])
                if words is right and midpoint(w) < cut:
                    extra_left.append(words[i])
    left.extend(extra_left)
    right.extend(extra_right)
    right.sort(key=lambda word: word.start_ms)


def join(parts, offset, duration):
    result = []
    for i, (part, words) in enumerate(parts):
        if part.decode_end > part.end:
            reconcile(words, parts[i + 1][1], part.end)
        for w in words:
            if part.start <= midpoint(w) < part.end:
                start, end = (
                    max(0, w.start_ms + offset),
                    min(duration, w.end_ms + offset),
                )
                if end > start:
                    result.append(
                        replace(w, start_ms=start, end_ms=end, partition_id=part.index)
                    )
                else:
                    raise ValueError(
                        "Speech lies outside the video. Check the stream offsets before dubbing."
                    )
    if not result:
        raise ValueError(
            "No usable speech. Check the audio, language and video selection."
        )
    return sorted(result, key=lambda w: w.start_ms)
