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
from dubbing.media.ffmpeg import extract, silence_ranges
from dubbing.media.ingest import acquire, check_space
from dubbing.synthesis.kokoro import Speech, assets
from dubbing.synthesis.render import render
from dubbing.synthesis.timing import assemble
from dubbing.transcription.phrases import build
from dubbing.transcription.speakers import assign, diarize, voices
from dubbing.transcription.whisper import transcribe, whisper_worker
from dubbing.translation.direct import pair_lines, time_english
from dubbing.translation.gemini import Gemini
from dubbing.translation.indic import translate as translate_indic


def edits(folder, lines):
    records = read(folder / "corrections.json", {})
    by_id = {line.id: line for line in lines}
    result = {}
    for key, pair in records.items():
        if key not in by_id:
            raise ValueError(f"Stale correction {key}. Check transcript.jsonl.")
        line = by_id[key]
        field = "source_text" if line.source_text else "original_english_text"
        if pair.get(field) != (line.source_text or line.english_text):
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
    english = None
    translator = args.translator
    with whisper_worker() as worker:
        if args.fast:
            with report.stage("Whisper translation"):
                english = transcribe(
                    path, media, args, cache, report, task="translate", worker=worker
                )
            words = None
        else:
            with report.stage("Recognition"):
                words = transcribe(path, media, args, cache, report, worker=worker)
                jsonl(folder / "source_words.jsonl", map(asdict, words))
            if translator == "auto":
                translator = "indic" if report.data["language"] == "hi" else "whisper"
            if client is None and translator == "whisper":
                with report.stage("Whisper translation"):
                    english = (
                        words
                        if report.data["language"] == "en"
                        else transcribe(
                            path,
                            media,
                            args,
                            cache,
                            report,
                            task="translate",
                            worker=worker,
                        )
                    )
    report.data["translator_used"] = translator
    if args.speakers == "auto":
        with report.stage("Speaker assignment"):
            turns = diarize(path, media.offset_ms, args.device, cache)
            if english is None:
                words = list(assign(words, turns))
            else:
                english = list(assign(english, turns))
    with report.stage("Phrases"):
        if args.fast:
            lines = time_english(
                english, media.duration_ms, silence_ranges(path, media.offset_ms)
            )
        elif english is None:
            lines = build(words, media.duration_ms)
        else:
            lines = pair_lines(words, english, media.duration_ms, keep_clauses=args.raw)
        if translator == "indic":
            with report.stage("IndicTrans2 translation"):
                translate_indic(lines, cache, report)
        cache.settings["voices"] = voices(lines, folder, args.voice)
        jsonl(folder / "transcript.jsonl", map(asdict, lines))
        cache.commit(
            "transcript.jsonl",
            fingerprint(
                list(map(asdict, words or [])), list(map(asdict, english or []))
            ),
        )
        corrections = {} if args.raw else edits(folder, lines)
        report.data["edited_lines"] = len(corrections)
        report.log("Phrases", f"{len(lines)} lines")
    with report.stage("Dubbing"), Speech(report, args.tts_device) as speech:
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
    return published


def run(args, key, start, *, display=None):
    base = local("jobs") / key
    with job_lock(base):
        report = Report(start, args.resume, display=display)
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
                folder = (
                    media.path.parent / "fast"
                    if args.fast
                    else (media.path.parent / "raw" if args.raw else media.path.parent)
                )
                if args.translator in {"auto", "indic"}:
                    folder = media.path.parent / f"{args.translator}-{args.model}"
                settings = {
                    "video_id": key,
                    "source_sha256": digest,
                    "model": args.model,
                    "language": args.language,
                    "device": args.device,
                    "speakers": args.speakers,
                    "translator": args.translator,
                    "raw": args.raw,
                    "fast": args.fast,
                    "gemini": args.gemini_model if client else None,
                    "partition_seconds": args.partition_seconds,
                }
                cache = Cache(folder, args.resume, settings)
            published = process(args, media, cache, report, client)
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
        return published
