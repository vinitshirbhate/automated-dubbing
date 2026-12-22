"""Stream probing and FFmpeg execution. No shell commands or video encoding."""

import json
import re
import subprocess
import wave

from dubbing.core.records import Media
from dubbing.core.storage import atomic


class MediaError(RuntimeError):
    pass


def run(*args, data=None):
    result = subprocess.run(args, input=data, capture_output=True, check=False)
    if result.returncode:
        detail = result.stderr.decode(errors="replace")[-1000:]
        raise MediaError(
            f"{args[0]} failed. Check media and available disk space. {detail}"
        )
    return result.stdout


def ffmpeg(*args, data=None):
    return run(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-xerror",
        *args,
        data=data,
    )


def silence_ranges(path, offset_ms):
    """Read quiet intervals from the extracted audio for one-pass alignment."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-i",
            str(path),
            "-af",
            "silencedetect=noise=-32dB:d=0.20",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        raise MediaError("FFmpeg could not measure source pauses.")
    start = None
    ranges = []
    for kind, value in re.findall(r"silence_(start|end): ([\d.]+)", result.stderr):
        stamp = round(float(value) * 1000) + offset_ms
        if kind == "start":
            start = stamp
        elif start is not None:
            ranges.append((start, stamp))
    return ranges


def duration(stream, container):
    if "duration" in stream:
        return round(float(stream["duration"]) * 1000)
    stamp = stream.get("tags", {}).get("DURATION")
    if stamp:
        h, m, s = map(float, stamp.split(":"))
        end = h * 3600 + m * 60 + s
    else:
        end = float(container["duration"])
    return round((end - float(stream.get("start_time", 0))) * 1000)


def probe(path, *, verify=False):
    info = json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            path,
        )
    )
    videos = [
        s
        for s in info["streams"]
        if s["codec_type"] == "video"
        and not s.get("disposition", {}).get("attached_pic")
    ]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if not videos or not audio:
        raise MediaError("Choose a playable video with an audio track.")
    v, a = videos[0], audio[0]
    length = duration(v, info["format"])
    offset = round(
        (float(a.get("start_time", 0)) - float(v.get("start_time", 0))) * 1000
    )
    if length <= 0:
        raise MediaError("Video has no measurable duration.")
    if verify:
        if len(audio) != 1 or a.get("tags", {}).get("language") != "eng":
            raise MediaError("Expected exactly one English audio stream.")
        if abs(offset) > 100 or abs(duration(a, info["format"]) - length) > 100:
            raise MediaError("Audio and video differ by more than 100 ms.")
    return Media(path, length, offset, v["codec_name"])


def extract(media, cache):
    name = "speech.wav"
    path = cache.folder / name
    key = cache.settings["source_sha256"]
    if not cache.valid(name, key):
        with atomic(path) as temp:
            ffmpeg(
                "-i",
                media.path,
                "-map",
                "0:a:0",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                temp,
            )
            with wave.open(str(temp)) as src:
                if not src.getnframes():
                    raise MediaError("Empty audio. Select another video.")
        cache.commit(name, key)
    return path
