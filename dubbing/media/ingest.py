"""Validate one YouTube ID and download to a private staging directory."""

import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from dubbing.core.storage import ROOT, checksum, local, read, save
from dubbing.media.ffmpeg import probe


def video_id(url):
    parsed = urlsplit(url)
    parts = parsed.path.strip("/").split("/")
    key = ""
    if parsed.hostname in {
        "youtube.com",
        "www.youtube.com",
        "music.youtube.com",
        "m.youtube.com",
    }:
        if parts == ["watch"]:
            key = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) == 2 and parts[0] in {"shorts", "embed", "live"}:
            key = parts[1]
    elif parsed.hostname in {"youtu.be", "www.youtu.be"} and len(parts) == 1:
        key = parts[0]
    if parsed.scheme not in {"http", "https"} or not re.fullmatch(
        r"[\w-]{11}", key, re.ASCII
    ):
        raise ValueError(
            "Provide a single YouTube video URL including its 11-character ID."
        )
    return key


def download(key, stage, report):
    from yt_dlp import YoutubeDL

    last = None

    def progress(event):
        nonlocal last
        total = event.get("total_bytes") or event.get("total_bytes_estimate")
        info = event.get("info_dict", {})
        stream = (
            "Audio"
            if info.get("vcodec") == "none"
            else "Video"
            if info.get("acodec") == "none"
            else "Media"
        )
        if total and event["status"] in {"downloading", "finished"}:
            downloaded = min(event.get("downloaded_bytes") or 0, total)
            percent = min(100, int(100 * downloaded / total))
            marker = (event.get("filename"), percent // 10)
            if marker != last or report.display:
                report.log(
                    "Download",
                    f"{stream} {percent}%",
                    completed=downloaded,
                    total=total,
                )
                last = marker

    runtimes = {name: {} for name in ("deno", "node") if shutil.which(name)}
    if not runtimes:
        raise RuntimeError("Install Deno or Node.js for YouTube extraction.")
    options = {
        "outtmpl": str(stage / "source.%(ext)s"),
        "noplaylist": True,
        "format": "bv[ext=mp4][vcodec^=avc1]+ba[ext=m4a]/b[ext=mp4]/bv+ba/b",
        "merge_output_format": "mp4/mkv",
        "quiet": True,
        "noprogress": True,
        "cachedir": False,
        "progress_hooks": [progress],
        "js_runtimes": runtimes,
        "retries": 3,
        "fragment_retries": 3,
        "skip_unavailable_fragments": False,
        "match_filter": lambda info, **kw: (
            "Choose a finished recording" if info.get("is_live") else None
        ),
    }
    with YoutubeDL(options) as client:
        client.extract_info(f"https://www.youtube.com/watch?v={key}", download=True)
    report.log("Download", "Checking downloaded media", activity=True)
    files = [
        p
        for p in stage.glob("source.*")
        if p.suffix in {".mp4", ".mkv", ".webm", ".mov"}
    ]
    if len(files) != 1:
        raise RuntimeError(
            "Could not download one complete video. Check availability and yt-dlp."
        )
    return files[0]


def acquire(key, base, resume, report):
    index = base / "latest.json"
    if resume and index.exists():
        record = read(index)
        path = local(record["file"], base)
        if path.is_file() and checksum(path) == record["sha256"]:
            report.data["source_reused"] = True
            report.log("Download", "Reusing verified source", activity=True)
            return probe(path), record["sha256"]
        report.warn("Source missing or damaged. Downloading again.")
    with TemporaryDirectory(dir=base) as staging:
        source = download(key, local(staging), report)
        probe(source)
        digest = checksum(source)
        path = base / digest[:16] / source.name
        path.parent.mkdir(exist_ok=True)
        source.replace(path)
        save(index, {"file": str(path.relative_to(base)), "sha256": digest})
        report.data["source_reused"] = False
        return probe(path), digest


def check_space(needed):
    if shutil.disk_usage(ROOT).free < needed:
        raise RuntimeError(
            f"Free at least {needed / 2**30:.2f} GiB on the project drive and resume."
        )
