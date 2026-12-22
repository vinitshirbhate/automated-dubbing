"""Compare direct English translation or ASR on identical audio."""

import argparse
import time
from dataclasses import asdict

from dubbing.cli import configure
from dubbing.core.records import Media
from dubbing.core.reporting import Report, redact
from dubbing.core.storage import Cache, checksum, job_lock, jsonl, local
from dubbing.media.ffmpeg import ffmpeg, probe
from dubbing.transcription.phrases import build
from dubbing.transcription.whisper import transcribe


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", help="Local source file from a job")
    cli.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    cli.add_argument("--language")
    cli.add_argument("--batch-size", type=int, choices=range(1, 17), default=4)
    cli.add_argument("--beam-size", type=int, choices=range(1, 6), default=5)
    cli.add_argument("--task", choices=("translate", "transcribe"), default="translate")
    cli.add_argument(
        "--full",
        action="store_true",
        help="Use the entire recording instead of up to five minutes",
    )
    cli.add_argument(
        "--models", nargs="+", choices=("small", "medium", "large-v3", "large-v3-turbo")
    )
    args = cli.parse_args()
    configure()
    media = probe(local(args.video))
    duration = media.duration_ms if args.full else min(300000, media.duration_ms)
    models = args.models or (
        ["small", "medium"]
        if args.task == "translate"
        else ["small", "medium", "large-v3-turbo"]
    )
    if args.task == "translate" and "large-v3-turbo" in models:
        cli.error("Turbo does not support direct translation.")
    root = (
        local("jobs/benchmarks") / checksum(media.path)[:16] / f"{args.task}-{duration}"
    )
    if (args.batch_size, args.beam_size) != (4, 5):
        root /= f"batch-{args.batch_size}-beam-{args.beam_size}"
    args.partition_seconds = 0
    failures = []
    with job_lock(root):
        for args.model in models:
            folder = root / args.model
            path = folder / "speech.wav"
            cache = Cache(folder, False, {"model": args.model})
            ffmpeg(
                "-y",
                "-i",
                media.path,
                "-map",
                "0:a:0",
                "-t",
                str(duration / 1000),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                path,
            )
            cache.commit("speech.wav", root.name)
            sample = Media(media.path, duration, media.offset_ms, media.codec)
            report = Report(time.monotonic(), False)
            report.data.update(
                duration_ms=duration, requested_model=args.model, task=args.task
            )
            try:
                with report.stage(args.task.capitalize()):
                    words = transcribe(
                        path, sample, args, cache, report, task=args.task
                    )
                lines = build(words, duration)
                if args.task == "translate":
                    for line in lines:
                        line.english_text, line.source_text = line.source_text, ""
                jsonl(folder / "transcript.jsonl", map(asdict, lines))
                report.data.update(words=len(words), lines=len(lines))
                report.data["status"] = "complete"
            except (ValueError, RuntimeError, OSError) as exc:
                failures.append(args.model)
                report.data.update(status="failed", error=redact(exc))
                report.warn(exc)
            finally:
                report.finish(folder)
            report.log("Results", folder)
    if failures:
        raise SystemExit(
            "Benchmark failed for "
            + ", ".join(failures)
            + ". Inspect the model metrics."
        )


if __name__ == "__main__":
    main()
