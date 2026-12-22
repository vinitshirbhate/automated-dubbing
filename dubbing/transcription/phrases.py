"""Join the original Whisper tokens before deciding when to start a new line."""

from dubbing.core.records import Line


def groups(words, *, direct=False, connected=()):
    group = []
    for word in words:
        if group:
            last = group[-1]
            length = last.end_ms - group[0].start_ms
            # Translated word times are approximate. Prefer sentence breaks
            # over cutting a clause into two unnatural fragments at ten seconds.
            timed_out = word.end_ms - group[0].start_ms > 10000
            if direct:
                timed_out = timed_out and (
                    last.text.rstrip().endswith(",") or length >= 14000
                )
            if (
                last.speaker_id != word.speaker_id
                or (
                    word.start_ms - last.end_ms >= (850 if direct else 500)
                    and word.start_ms not in connected
                )
                or timed_out
                or (
                    length >= (3200 if direct else 1500)
                    and last.text.rstrip().endswith(tuple(".!?。？！।"))
                )
                or (
                    not direct
                    and length >= 6000
                    and last.text.rstrip().endswith(tuple(",;:，"))
                )
            ):
                yield group
                group = []
        group.append(word)
    if group:
        yield group


def build(words, duration, *, direct=False, connected=()):
    lines = []
    for i, group in enumerate(groups(words, direct=direct, connected=connected), 1):
        first = group[0]
        text = "".join(w.text for w in group).strip()
        end = max(w.end_ms for w in group)
        if not text or not 0 <= first.start_ms < end <= duration:
            raise ValueError("Invalid speech interval. Review the word timestamps.")
        line = Line(
            f"L{i:05}", first.start_ms, end, text, first.speaker_id, first.partition_id
        )
        for flag in dict.fromkeys(w.review_reason for w in group if w.review_reason):
            line.flag(flag)
        lines.append(line)
    if not lines:
        raise ValueError("No usable speech. Choose a recording with dialogue.")
    set_windows(lines, duration, allow_rounding_overlap=direct)
    return lines


def set_windows(lines, duration, *, allow_rounding_overlap=False):
    for i, line in enumerate(lines):
        limit = lines[i + 1].start_ms if i + 1 < len(lines) else duration
        gap = limit - line.end_ms
        if (
            allow_rounding_overlap
            and gap == -1
            and i + 1 < len(lines)
            and limit > line.start_ms
            and line.speaker_id == lines[i + 1].speaker_id
        ):
            # A translated word's minimum one-millisecond span can cross the cue boundary.
            line.end_ms = limit
            gap = 0
        if gap < 0 and "overlapping source intervals" not in line.review_reason:
            line.flag("overlapping source intervals")
        line.window_ms = line.end_ms - line.start_ms + min(250, max(0, gap - 100))
