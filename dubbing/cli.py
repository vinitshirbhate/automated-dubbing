import argparse
import os
import shutil
import sys
import time
from contextlib import nullcontext
from importlib.util import find_spec

from dubbing.core.reporting import console, redact
from dubbing.core.storage import local
from dubbing.media.ingest import video_id


def parser():
    cli = argparse.ArgumentParser(
        description="Dub a single YouTube video into English."
    )
    cli.add_argument("url", nargs="?", help="YouTube URL. Omit for guided input.")
    cli.add_argument(
        "--output", help="Output path. Defaults to dub.mp4 for direct use."
    )
    cli.add_argument("--plain", action="store_true", help="Use line-by-line logs.")
    cli.add_argument(
        "--model",
        choices=["small", "medium", "large-v3-turbo", "large-v3"],
        default="medium",
    )
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    cli.add_argument("--tts-device", choices=["cpu", "cuda", "auto"], default="auto")
    cli.add_argument(
        "--fast",
        action="store_true",
        help="Use one Whisper pass and its English timings.",
    )
    cli.add_argument("--batch-size", type=int, choices=range(1, 17), default=4)
    cli.add_argument("--beam-size", type=int, choices=range(1, 6), default=5)
    cli.add_argument("--language", help="Source language code, e.g. hi, fr or de")
    cli.add_argument(
        "--translator",
        choices=["whisper", "indic", "auto", "gemini"],
        default="whisper",
        help="Translate speech directly with Whisper (default) or send source text to Gemini.",
    )
    cli.add_argument(
        "--gemini-model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    )
    cli.add_argument(
        "--partition-seconds",
        type=int,
        default=0,
        help="Recovery interval. 0 uses native batching.",
    )
    cli.add_argument("--speakers", choices=["single", "auto"], default="single")
    cli.add_argument(
        "--voice",
        help="Single English voice, default af_sky for --raw, af_heart otherwise",
    )
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--raw",
        action="store_true",
        help="Keep a separate, unedited Whisper run without corrections.",
    )
    cli.add_argument("--overwrite", action="store_true")
    return cli


def configure():
    # Configure caches before importing any model, downloader or worker.
    temp = local(".tmp")
    temp.mkdir(exist_ok=True)
    os.environ.update(
        TEMP=str(temp),
        TMP=str(temp),
        TMPDIR=str(temp),
        HF_HOME=str(local(".models/hf")),
        HF_HUB_CACHE=str(local(".models/hf/hub")),
        TORCH_HOME=str(local(".models/torch")),
        XDG_CACHE_HOME=str(local(".models")),
        DENO_DIR=str(local(".models/deno")),
        CUDA_CACHE_PATH=str(local(".models/cuda")),
        HF_XET_CACHE=str(local(".models/hf/xet")),
        HF_HUB_DISABLE_XET="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYANNOTE_METRICS_ENABLED="0",
    )


def output_path(value, overwrite):
    path = local(value)
    if path.suffix.lower() not in {".mp4", ".mkv"} or path.is_relative_to(
        local("jobs")
    ):
        raise ValueError("Choose an MP4 or MKV output outside the jobs directory.")
    if path.exists() and not overwrite:
        raise FileExistsError(
            "Output exists. Use --overwrite or choose a new --output path."
        )
    return path


def validate(args):
    key = video_id(args.url)
    if args.fast and args.translator != "whisper":
        raise ValueError("--fast is available only with --translator whisper.")
    if args.raw and args.translator == "gemini":
        raise ValueError("--raw requires a local translator.")
    args.output = output_path(
        args.output if args.output is not None else "dub.mp4", args.overwrite
    )
    if args.partition_seconds and args.partition_seconds < 15:
        raise ValueError("Choose a partition of at least 15 seconds or 0 to disable.")
    if args.speakers == "auto":
        if args.voice:
            raise ValueError(
                "Use voices.json for --speakers auto or select --speakers single."
            )
        if not os.getenv("HF_TOKEN") or not find_spec("pyannote"):
            raise ValueError(
                "Run uv sync --extra speakers and set HF_TOKEN for Community-1."
            )
    else:
        args.voice = args.voice or ("af_sky" if args.raw else "af_heart")
    for exe in ("ffmpeg", "ffprobe"):
        if not shutil.which(exe):
            raise ValueError(f"Install {exe} and add it to PATH.")
    if args.translator in {"whisper", "auto"} and args.model == "large-v3-turbo":
        raise ValueError(
            "Whisper Turbo is transcription-only. Use small, medium or large-v3 for direct translation."
        )
    if args.translator == "gemini" and not os.getenv("GEMINI_API_KEY"):
        raise ValueError(
            "Set GEMINI_API_KEY in your environment to enable translation."
        )
    return key


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.url is None:
            if not sys.stdin.isatty() or not console.is_terminal:
                raise ValueError(
                    "Provide a YouTube URL when running without a terminal."
                )
            from dubbing.ui.prompts import guide

            try:
                guide(args, console, output_path)
            except EOFError:
                console.print("Input closed.")
                return 1
        start = time.monotonic()
        configure()
        key = validate(args)
        from dubbing.pipeline import run
        from dubbing.ui.progress import LiveProgress

        live = console.is_terminal and not console.is_dumb_terminal and not args.plain
        with LiveProgress(console) if live else nullcontext() as display:
            run(args, key, start, display=display)
    except KeyboardInterrupt:
        console.print("Interrupted. Run again with --resume.")
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary, redact provider errors
        console.print(f"Error | {redact(exc)}")
        return 1
    return 0
