"""Match native speech to Whisper's translated phrases for side-by-side review."""

from bisect import bisect_right
from dataclasses import replace
from itertools import pairwise

from dubbing.transcription.phrases import build, set_windows


def time_english(words, duration, silences):
    """Keep English timestamps and use source-audio pauses to size the windows."""
    silence_ends = [end for _, end in silences]
    connected = set()
    for left, right in pairwise(words):
        pause = bisect_right(silence_ends, left.end_ms)
        quiet_between = pause < len(silences) and silences[pause][0] < right.start_ms
        if 850 <= right.start_ms - left.end_ms <= 2500 and not quiet_between:
            connected.add(right.start_ms)
    lines = build(words, duration, direct=True, connected=connected)
    for index, line in enumerate(lines):
        next_start = lines[index + 1].start_ms if index + 1 < len(lines) else duration
        limit = min(next_start, line.end_ms + 2500)
        pause = bisect_right(silence_ends, line.end_ms)
        if pause < len(silences):
            limit = min(limit, max(silences[pause][0], line.end_ms))
        line.end_ms = max(line.end_ms, limit)
        line.english_text, line.source_text = line.source_text, ""
    # Short cues often leave too little room for natural English. Join adjacent
    # cues across a brief pause, within the same speaker turn.
    cues = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if index < len(lines):
            following = lines[index]
            if (
                line.end_ms - line.start_ms <= 4000
                and 0 <= following.start_ms - line.end_ms <= 850
                and following.end_ms - line.start_ms <= 12000
                and line.speaker_id == following.speaker_id
                and not line.review_reason
                and not following.review_reason
            ):
                line.english_text += " " + following.english_text
                line.end_ms = following.end_ms
                index += 1
        line.id = f"L{len(cues) + 1:05}"
        cues.append(line)
    set_windows(cues, duration)
    return attach_short_cues(cues, duration)


def attach_short_cues(cues, duration):
    """Keep timestamp fragments with their neighboring speech and preserve cue IDs."""
    index = 0
    while index < len(cues):
        cue = cues[index]
        if cue.window_ms >= 600 or cue.review_reason:
            index += 1
            continue
        candidates = []
        for neighbor in (index - 1, index + 1):
            if not 0 <= neighbor < len(cues):
                continue
            other = cues[neighbor]
            left, right = (other, cue) if neighbor < index else (cue, other)
            gap = right.start_ms - left.end_ms
            if (
                other.speaker_id == cue.speaker_id
                and not other.review_reason
                and 0 <= gap <= 2000
                and right.end_ms - left.start_ms <= 16000
            ):
                ends_sentence = left.english_text.endswith((".", "!", "?"))
                candidates.append((ends_sentence, gap, neighbor))
        if not candidates:
            index += 1
            continue
        _, _, neighbor = min(candidates)
        first, last = sorted((index, neighbor))
        left, right = cues[first], cues[last]
        cues[first : last + 1] = [
            replace(
                cues[neighbor],
                start_ms=left.start_ms,
                end_ms=right.end_ms,
                english_text=f"{left.english_text} {right.english_text}",
                window_ms=right.end_ms - left.start_ms,
            )
        ]
        index = first
    set_windows(cues, duration)
    return cues


def _continuous_clauses(source, english):
    """Don't split on a translated comma when the source kept speaking."""
    ends = [word.end_ms for word in source]
    result = set()
    for left, right in pairwise(english):
        if (
            not left.text.endswith(",")
            or not 850 <= right.start_ms - left.end_ms <= 2000
        ):
            continue
        lo = bisect_right(ends, left.end_ms)
        hi = bisect_right(ends, right.start_ms)
        tokens = source[max(0, lo - 1) : hi + 1]
        if (
            tokens
            and tokens[0].start_ms <= left.end_ms
            and tokens[-1].end_ms >= right.start_ms
            and all(b.start_ms - a.end_ms < 500 for a, b in pairwise(tokens))
        ):
            result.add(right.start_ms)
    return result


def pair_lines(source, english, duration, *, keep_clauses=True):
    # Translation may reorder words. Never pair the two token streams by index.
    # Keep the English timing and assign each source token to its nearest window.
    aligned = []
    for word in english:
        if (
            aligned
            and aligned[-1].end_ms == word.start_ms + 1
            and aligned[-1].start_ms < word.start_ms
        ):
            aligned[-1] = replace(aligned[-1], end_ms=word.start_ms)
        aligned.append(word)
    connected = _continuous_clauses(source, aligned) if keep_clauses else set()
    lines = build(aligned, duration, direct=True, connected=connected)
    cuts = [(prev.end_ms + nxt.start_ms) / 2 for prev, nxt in pairwise(lines)]
    originals = [[] for _ in lines]
    for word in source:
        index = bisect_right(cuts, (word.start_ms + word.end_ms) / 2)
        line = lines[index]
        originals[index].append(word)
        if word.review_reason and word.review_reason not in line.review_reason:
            line.flag(word.review_reason)
    for i, (line, parts) in enumerate(zip(lines, originals)):
        line.english_text = line.source_text
        line.source_text = "".join(w.text for w in parts).strip()
        if not parts:
            raise ValueError(
                f"No source speech matched {line.id}. Review timestamps or try another model."
            )
        # Cross-language alignment can end an English sentence early. Follow
        # the contiguous source tail, stopping at the first real pause.
        limit = lines[i + 1].start_ms if i + 1 < len(lines) else duration
        for word in parts:
            if word.start_ms - line.end_ms >= 500 or word.end_ms < line.start_ms - 1500:
                line.flag("unmatched source speech")
                break
            line.end_ms = max(line.end_ms, min(word.end_ms, limit))
    set_windows(lines, duration)
    return lines
