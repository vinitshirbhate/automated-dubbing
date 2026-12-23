"""Verify a temporary mux before publishing the requested output."""

import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dubbing.core.storage import atomic
from dubbing.media.ffmpeg import MediaError, ffmpeg, probe


def audit_audio(timeline, decoded):
    with wave.open(str(timeline)) as expected, wave.open(str(decoded)) as actual:
        if abs(expected.getnframes() - actual.getnframes()) > 2400:
            raise MediaError("Decoded soundtrack duration differs by more than 100 ms.")
        # Compare envelope energy over 100 ms windows, allowing AAC encoder delay.
        previous = 0
        current = energy(actual)
        while (reference := energy(expected)) is not None:
            following = energy(actual)
            if (
                reference > 100
                and max(previous, current or 0, following or 0) < reference * 0.08
            ):
                raise MediaError(
                    f"Missing encoded speech near {expected.tell() / 24000:.2f}s."
                )
            previous, current = current or 0, following


def energy(stream):
    pcm = np.frombuffer(stream.readframes(2400), "<i2").astype(float)
    if not pcm.size:
        return None
    if np.max(np.abs(pcm)) >= 32767:
        raise MediaError("Clipping detected in audio. Reduce speech gain.")
    return np.sqrt(np.mean(pcm**2))


def verify(media, draft, timeline):
    result = probe(draft, verify=True)
    if result.codec != media.codec or abs(result.duration_ms - media.duration_ms) > 100:
        raise MediaError("Video stream changed or ending lost during mux.")
    with TemporaryDirectory(dir=timeline.parent) as folder:
        decoded = Path(folder) / "decoded.wav"
        ffmpeg(
            "-i",
            draft,
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            decoded,
        )
        audit_audio(timeline, decoded)


def export(media, timeline, output, overwrite, report):
    choices = [output]
    if output.suffix.lower() == ".mp4":
        choices.append(output.with_suffix(".mkv"))
    for path in choices:
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"{path} exists. Choose another path or pass --overwrite."
            )
        try:
            with atomic(path, replace=overwrite) as draft:
                report.log("Export", f"Muxing {path.suffix[1:].upper()}", activity=True)
                flags = (
                    ["-movflags", "+faststart"] if path.suffix.lower() == ".mp4" else []
                )
                ffmpeg(
                    "-i",
                    media.path,
                    "-i",
                    timeline,
                    "-map",
                    "0:V:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-metadata:s:a:0",
                    "language=eng",
                    *flags,
                    draft,
                )
                report.log("Export", "Decoding and verifying the draft", activity=True)
                verify(media, draft, timeline)
            return path
        except MediaError as exc:
            if path == choices[-1]:
                raise
            report.warn(f"MP4 mux or validation failed. Trying MKV. {exc}")
