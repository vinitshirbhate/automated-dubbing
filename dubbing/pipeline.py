"""The main process owns all durable job state."""

from dataclasses import asdict

from dubbing.core.reporting import Report, redact
from dubbing.core.storage import (
    Cache,
    checksum,
    fingerprint,
    job_lock,
    jsonl,
    local,
    read,
)
from dubbing.media.export import export
from dubbing.media.ffmpeg import extract
from dubbing.media.ingest import acquire, check_space
from dubbing.synthesis.kokoro import Speech, assets
from dubbing.synthesis.render import render
from dubbing.synthesis.timing import assemble
from dubbing.transcription.phrases import build
from dubbing.transcription.speakers import assign, diarize, voices
from dubbing.transcription.whisper import transcribe
from dubbing.translation.direct import pair_lines
from dubbing.translation.gemini import Gemini


def edits(folder, lines):
    records = read(folder / "corrections.json", {})
    by_id = {line.id: line for line in lines}
    result = {}
    for key, pair in records.items():
        if key not in by_id or pair["source_text"] != by_id[key].source_text:
            raise ValueError(f"Stale correction {key}. Check transcript.jsonl.")
        text = pair["english_text"].strip()
        if not text:
            raise ValueError(f"Empty correction for {key}.")
        result[key] = text
    return result


def process(args, media, cache, report, client):
    folder = cache.folder
    report.log("Job", str(folder))
    report.data.update(
        duration_ms=media.duration_ms,
        offset_ms=media.offset_ms,
        video_codec=media.codec,
        settings=cache.settings,
    )
    check_space(media.path.stat().st_size + media.duration_ms * 200)
    with report.stage("Extract"):
        path = extract(media, cache)
    with report.stage("Recognition"):
        words = transcribe(path, media, args, cache, report)
        jsonl(folder / "source_words.jsonl", map(asdict, words))
    english = None
    if client is None:
        with report.stage("Whisper translation"):
            english = (
                words
                if report.data["language"] == "en"
                else transcribe(path, media, args, cache, report, task="translate")
            )
    if args.speakers == "auto":
        with report.stage("Speaker assignment"):
            turns = diarize(path, media.offset_ms, args.device, cache)
            if english is None:
                words = list(assign(words, turns))
            else:
                english = list(assign(english, turns))
    with report.stage("Phrases"):
        lines = (
            build(words, media.duration_ms)
            if english is None
            else pair_lines(words, english, media.duration_ms, keep_clauses=args.raw)
        )
        cache.settings["voices"] = voices(lines, folder, args.voice)
        jsonl(folder / "transcript.jsonl", map(asdict, lines))
        cache.commit(
            "transcript.jsonl",
            fingerprint(list(map(asdict, words)), list(map(asdict, english or []))),
        )
        corrections = {} if args.raw else edits(folder, lines)
        report.data["edited_lines"] = len(corrections)
        report.log("Phrases", f"{len(lines)} lines")
    with report.stage("Dubbing"), Speech(report) as speech:
        render(lines, client, speech, cache, report, corrections)
    with report.stage("Assembly"):
        timeline = assemble(lines, media.duration_ms, folder)
        cache.commit("timeline.wav", cache.entries["translations.jsonl"]["sha256"])
    with report.stage("Export and validation"):
        published = export(media, timeline, args.output, args.overwrite, report)
        report.data.update(output=str(published), output_sha256=checksum(published))
        cache.settings["export"] = {
            "path": str(published),
            "sha256": report.data["output_sha256"],
            "timeline": cache.entries["timeline.wav"]["sha256"],
        }
        cache.flush()
        report.log("Output", str(published))


def run(args, key, start):
    base = local("jobs") / key
    with job_lock(base):
        report = Report(start, args.resume)
        folder = base
        cache = None
        try:
            with report.stage("Preflight"):
                client = None
                if args.translator == "gemini":
                    client = Gemini(args.gemini_model, report)
                    client.request()
                check_space(512 * 1024**2)
                assets()
            with report.stage("Download"):
                media, digest = acquire(key, base, args.resume, report)
                folder = media.path.parent / "raw" if args.raw else media.path.parent
                settings = {
                    "video_id": key,
                    "source_sha256": digest,
                    "model": args.model,
                    "language": args.language,
                    "device": args.device,
                    "speakers": args.speakers,
                    "translator": args.translator,
                    "raw": args.raw,
                    "gemini": args.gemini_model if client else None,
                    "partition_seconds": args.partition_seconds,
                }
                cache = Cache(folder, args.resume, settings)
            process(args, media, cache, report, client)
            report.data["status"] = "complete"
        except KeyboardInterrupt:
            report.data["status"] = "interrupted"
            raise
        except Exception as exc:
            report.data.update(status="failed", error=redact(exc))
            report.log(
                report.data["stage"],
                "Failed. Fix the reported issue and rerun with --resume.",
            )
            raise
        finally:
            report.data["cache_hits"] = cache.hits if cache else 0
            report.finish(folder)
