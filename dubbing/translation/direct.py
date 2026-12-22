"""Match native speech to Whisper's translated phrases for side-by-side review."""

from bisect import bisect_right
from dataclasses import replace
from itertools import pairwise

from dubbing.transcription.phrases import build, set_windows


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
