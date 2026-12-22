"""Local Hindi-to-English translation of timestamped Whisper phrases."""

import os
import sys
import unicodedata
from pathlib import Path

from dubbing.core.cuda import load_cuda_libraries
from dubbing.core.storage import fingerprint, local, read, save
from dubbing.transcription.whisper import whisper_worker

REPO = "adalat-ai/ct2-rotary-indictrans2-indic-en-dist-200M"
REVISION = "04be9841e34be37884afc700e096bf998e3ae21d"
SUBDIR = "indic-en-200m-ct2/ctranslate2_model"


def _translate(phrases, device):
    runtime = local(".runtime/indic")
    if runtime.is_dir():
        sys.path.insert(0, str(runtime))
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError(
            "Install SentencePiece using the IndicTrans2 setup in README.md."
        ) from exc
    import ctranslate2
    from huggingface_hub import snapshot_download

    folder = (
        Path(snapshot_download(REPO, revision=REVISION, allow_patterns=[SUBDIR + "/*"]))
        / SUBDIR
    )
    cuda_handles = load_cuda_libraries() if device == "cuda" and os.name == "nt" else []
    source = spm.SentencePieceProcessor(model_file=str(folder / "vocab/model.SRC"))
    target = spm.SentencePieceProcessor(model_file=str(folder / "vocab/model.TGT"))
    model = ctranslate2.Translator(
        str(folder),
        device=device,
        compute_type="int8_float16" if device == "cuda" else "int8",
    )
    inputs = [
        [
            "hin_Deva",
            "eng_Latn",
            *source.encode(unicodedata.normalize("NFC", phrase), out_type=str),
        ]
        for phrase in phrases
    ]
    if any(len(tokens) > 256 for tokens in inputs):
        raise ValueError(
            "IndicTrans2 input exceeds the phrase limit. Review the source transcript."
        )
    results = model.translate_batch(
        inputs,
        max_batch_size=1024,
        batch_type="tokens",
        max_input_length=256,
        beam_size=5,
    )
    del model, cuda_handles
    return [target.decode(row.hypotheses[0]).strip() for row in results]


def translate(lines, cache, report):
    language = report.data["language"]
    if language == "en":
        for line in lines:
            line.english_text = line.source_text
        return
    if language != "hi":
        raise ValueError(
            "The IndicTrans2 route currently supports Hindi. Use --translator whisper for this language."
        )
    phrases = [line.source_text for line in lines]
    device = report.data["device"]
    name = "indic-english.json"
    key = fingerprint(REPO, REVISION, phrases, device)
    if cache.valid(name, key):
        results = read(cache.folder / name)
    else:
        with whisper_worker() as worker:
            results = worker.submit(_translate, phrases, device).result()
        if len(results) != len(lines) or any(not text for text in results):
            raise ValueError("IndicTrans2 returned incomplete translations.")
        save(cache.folder / name, results)
        cache.commit(name, key)
    for line, text in zip(lines, results, strict=True):
        line.english_text = text
    report.data["indictrans2"] = {"model": REPO, "revision": REVISION, "device": device}
