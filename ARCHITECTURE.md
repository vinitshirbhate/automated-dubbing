# Video dubbing architecture and file guide

The [system high-level design](SYSTEM_HLD.md) shows the boundaries and recovery flow for the optimized submission pipeline.

The application accepts a YouTube URL, translates spoken audio into English, and exports the original video with an English soundtrack. The submission run used Faster-Whisper Medium and Kokoro ONNX on the RTX 3060. It processed the **34:27** source in **4:43.77 of measured program time**, including the download and verified export. Six cues needed manual wording edits between the first run and the resume. The timing excludes that editing time. [Benchmark results and method](BENCHMARK.md)

## How a job runs

```mermaid
flowchart LR
    A[YouTube URL] --> B[Download and probe source]
    B --> C[Extract 16 kHz mono audio]
    C --> D[Whisper Medium translates on CUDA]
    D --> E[Group English words into timed cues]
    C --> E
    E --> F[Kokoro synthesizes English on CUDA]
    F --> G[Fit clips and assemble timed soundtrack]
    G --> H[FFmpeg muxes and verifies output]
    B --> H
    H --> I[English MP4]
    E -. Draft and corrections .-> J[Job folder]
    F -. Clip checkpoints .-> J
    H -. Export records and metrics .-> J
```

1. **Ingest.** yt-dlp downloads the source. FFprobe checks the streams, video duration and audio start offset. FFmpeg extracts the first audio track as 16 kHz mono PCM for recognition.
2. **Translate.** In `--fast` mode, Whisper decodes speech into timestamped English in a single pass. Standard mode also produces a native transcript for side-by-side review. Optional routes use IndicTrans2 for Hindi text or Gemini for text translation. Optional Pyannote diarization assigns persistent Kokoro presets to speaker turns and flags ambiguous or overlapping speech.
3. **Schedule.** Python groups words into cues, using pauses, punctuation and speaker changes. The fast path uses source silence to help size windows and combines some nearby short cues from the same speaker. The job saves the English draft so edits can be checked against the exact text they replace.
4. **Synthesize and align.** Kokoro generates one 24 kHz PCM clip per cue. The timing code can trim quiet margins and speed up a clip by at most **1.10×**. Long clips that still exceed their windows block export. Assembly places each clip at its planned sample offset and fills gaps with silence.
5. **Publish.** FFmpeg copies the video stream, encodes the new soundtrack as English AAC and writes a temporary export. The pipeline checks stream layout and duration, decodes the draft, and compares the decoded audio with the assembled soundtrack before publishing. Matching source and output video hashes were checked separately for the benchmark.

## What each project file does

### Entry points, configuration and documents

| File | Responsibility |
| --- | --- |
| [main.py](main.py) | Launches the command-line application. |
| [pyproject.toml](pyproject.toml) | Declares Python compatibility, runtime dependencies, optional CUDA and speaker extras, and test configuration. |
| [uv.lock](uv.lock) | Records resolved dependency versions and artifacts for repeatable installation with uv. |
| [.python-version](.python-version) | Selects the project’s Python version for uv. |
| [.gitignore](.gitignore) | Excludes generated media, jobs, environments, model caches and local assignment documents from Git. |
| [README.md](README.md) | Covers setup, commands, GPU runtime configuration and troubleshooting. |
| [BENCHMARK.md](BENCHMARK.md) | Records workload, hardware, settings, timings, verification and model comparisons. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Maps the implementation and explains the design decisions. |
| [SYSTEM_HLD.md](SYSTEM_HLD.md) | Documents the optimized submission pipeline, system boundaries, recovery and verification. |
| [docs/Automated-Video-Dubbing-Assignment.pdf](docs/Automated-Video-Dubbing-Assignment.pdf) | Contains the assignment brief, submission requirements and evaluation criteria. |
| [docs/Video_Dubbing_PRD.md](docs/Video_Dubbing_PRD.md) | Defines product requirements, acceptance targets and the listening-review procedure. |
| [docs/Video_Dubbing_TRD.md](docs/Video_Dubbing_TRD.md) | Describes technical contracts, data flow, failure handling and test strategy. |
| [docs/Video_Dubbing_Architecture.excalidraw](docs/Video_Dubbing_Architecture.excalidraw) | Contains the editable system architecture diagram. |

### Application modules

The `__init__.py` files mark and describe the `dubbing`, `core`, `media`, `transcription`, `translation`, `synthesis` and `ui` packages.

| File | Responsibility |
| --- | --- |
| [dubbing/cli.py](dubbing/cli.py) | Parses flags, validates configuration and tools, and directs temporary files and model caches into the workspace. |
| [dubbing/ui/prompts.py](dubbing/ui/prompts.py) | Guides terminal users through the source URL, output path, workflow and resume choice. |
| [dubbing/ui/progress.py](dubbing/ui/progress.py) | Renders live stage states, elapsed time and measured work counts with Rich. |
| [dubbing/pipeline.py](dubbing/pipeline.py) | Coordinates the stages, owns job state, applies text corrections and records completion or failure. |
| [dubbing/benchmark.py](dubbing/benchmark.py) | Compares Whisper models and decoding settings on identical extracted audio. Full export timings come from the main CLI job metrics. |
| [dubbing/core/records.py](dubbing/core/records.py) | Defines shared media, word, speaker-turn and cue records. |
| [dubbing/core/storage.py](dubbing/core/storage.py) | Provides workspace path checks, job locks, atomic writes, hashes and checkpoint validation. |
| [dubbing/core/reporting.py](dubbing/core/reporting.py) | Prints progress, records stage timings and warnings, and samples GPU memory. |
| [dubbing/core/cuda.py](dubbing/core/cuda.py) | Locates and loads shared CUDA libraries for Windows model workers. |
| [dubbing/media/ingest.py](dubbing/media/ingest.py) | Validates YouTube URLs, downloads source files, checks disk space and reuses a verified download on resume. |
| [dubbing/media/ffmpeg.py](dubbing/media/ffmpeg.py) | Wraps FFmpeg and FFprobe, inspects streams, extracts speech audio and detects silence. |
| [dubbing/media/export.py](dubbing/media/export.py) | Muxes the new AAC track, verifies the draft, and publishes the MP4 or falls back to MKV on a media error. |
| [dubbing/transcription/whisper.py](dubbing/transcription/whisper.py) | Loads Faster-Whisper, runs batched recognition or translation, checkpoints timestamped words and reduces the CUDA batch size on out-of-memory errors. |
| [dubbing/transcription/partitions.py](dubbing/transcription/partitions.py) | Supports optional recovery partitions near pauses, reconciles overlaps and maps words onto the video timeline. |
| [dubbing/transcription/phrases.py](dubbing/transcription/phrases.py) | Groups words into cues, splits at speaker changes and calculates timing windows. |
| [dubbing/transcription/speakers.py](dubbing/transcription/speakers.py) | Runs optional Pyannote Community-1 diarization, assigns words to speaker turns and persists distinct Kokoro presets. |
| [dubbing/translation/direct.py](dubbing/translation/direct.py) | Builds fast-path English cues from translated timestamps and source pauses, or pairs English with native text for review. |
| [dubbing/translation/batches.py](dubbing/translation/batches.py) | Applies local text overrides and handles optional Gemini batching, caching and shortening requests. |
| [dubbing/translation/gemini.py](dubbing/translation/gemini.py) | Builds and validates Gemini translation requests and their structured results. |
| [dubbing/translation/indic.py](dubbing/translation/indic.py) | Implements the optional local Hindi-to-English route using the distilled IndicTrans2 model with CTranslate2. |
| [dubbing/synthesis/kokoro.py](dubbing/synthesis/kokoro.py) | Verifies model assets, loads one Kokoro worker, selects the ONNX Runtime provider, and turns English text into PCM. |
| [dubbing/synthesis/render.py](dubbing/synthesis/render.py) | Coordinates synthesis and timing checks, saves or restores individual clips, and blocks export when cues need review. |
| [dubbing/synthesis/timing.py](dubbing/synthesis/timing.py) | Measures and fits clips, writes WAVs and assembles the final soundtrack sample by sample. |

### Tests

| File | What it covers |
| --- | --- |
| [tests/unit/test_contracts.py](tests/unit/test_contracts.py) | URL validation, partition seams, speaker assignment, cue windows, translation response contracts and timing limits. |
| [tests/unit/test_direct.py](tests/unit/test_direct.py) | Direct translation options, native and English alignment, pause handling, stale corrections and overrun behavior. |
| [tests/unit/test_gemini.py](tests/unit/test_gemini.py) | Gemini response repair and invalid-credential handling with simulated responses. |
| [tests/unit/test_render.py](tests/unit/test_render.py) | Clip recovery, corrupt checkpoints, interrupted synthesis, overruns and ordered assembly. |
| [tests/unit/test_terminal.py](tests/unit/test_terminal.py) | Guided input, live progress states and backward-compatible direct CLI defaults. |
| [tests/integration/test_media.py](tests/integration/test_media.py) | Real FFmpeg time adjustment, stream copy, audio offsets, ending preservation and export validation. |
| [tests/integration/test_smoke.py](tests/integration/test_smoke.py) | Opt-in checks using real Whisper and Kokoro models on short English and French inputs. |

### Generated files

Job files appear under `jobs/<video-id>/<source-hash>/`. `latest.json` points to the current verified download, `.lock` prevents concurrent changes to the job, and `source.*` is the downloaded media. The `fast/`, `raw/` and translator-specific folders keep different workflows organized. Repeated files such as per-cue WAVs follow the conventions below.

| File or location | Meaning |
| --- | --- |
| `speech.wav`, `recognition/<task>/*.json` | Extracted speech and recognition or translation checkpoints. |
| `source_words.jsonl`, `transcript.jsonl` | Native timestamped words when collected, and the initial timed cues. |
| `turns.jsonl`, `voices.json` | Optional diarization turns and persistent speaker-to-voice mappings. |
| `corrections.json`, `translations.jsonl` | Manual text overrides and the final cue records with timing, review and clip status. |
| `clips/*.wav`, `clips/*.json` | Individual English clips and metadata used to validate them on resume. |
| `batches/*.json`, `indic-english.json` | Cached results for the optional Gemini and IndicTrans2 routes. |
| `timeline.wav` | The assembled English soundtrack with all clips placed on the video timeline. |
| `manifest.json`, `metrics.json` | Artifact fingerprints and job settings, plus measured timings, warnings, sampled GPU peak and attempt status. |
| `jobs/benchmarks/` | Model and decoder comparison results from `dubbing.benchmark`. |
| `9kvItuiSh2I-*.mp4` | Earlier short-clip development exports from different passes. |
| `uTMj5sEjY6c-optimized.mp4` | Verified 34-minute English export used for the submission benchmark. |
| `rGGvSHT0Hus-optimized.mp4` | Verified two-hour English export used for the submission benchmark. |
| `.venv/`, `.uv-cache/`, `.uv-python/`, `.models/`, `.runtime/`, `.tmp/` | Local Python environment, uv package cache and interpreter, model assets, optional runtimes and temporary files. |

## Optimizations and measured impact

The before-and-after comparison uses the same 5:27 development clip and already-installed weights for both fresh runs. The following stage names match the measurements in [BENCHMARK.md](BENCHMARK.md).

| Change | Why it helps | Evidence |
| --- | --- | --- |
| Direct English decoding with `--fast` | Skips the native transcription pass when the required deliverable is English audio. | Removed a **33.94 s** pass on the development clip. English decoding still took **13.34 s**. |
| CUDA Kokoro, persistent phonemizers and pause-aware cue grouping | Moves speech inference to the GPU, reuses phonemizer instances and can reduce the number of clips for short nearby cues. | The combined synthesis and timing stage fell from **80.00 s to 21.75 s** on the development clip. The run also changed cue grouping, so the individual speedups are unmeasured. |
| Batched, quantized Whisper on CUDA | Gives the GPU multiple audio chunks per batch and reduces model memory use. The two-pass path also shares one loaded model. | Default batch 4 and beam 5 took **13.94 s** in a separate decoding sweep. Batch 8 and beam 3 took **10.28 s**. The sweep did not establish a quality improvement, so the submission retained batch 4 and beam 5. |
| Sequential model workers | Keeps a model loaded across its work and releases Whisper before Kokoro starts, reducing simultaneous VRAM demand. | The 34-minute benchmark peaked at **2,034 MiB** of sampled device-wide GPU memory. Sampling every three seconds can miss short peaks. |
| Per-cue checkpoints and overlapping CPU timing work | Reuses completed clips after an edit or interruption. CPU timing work can run while the next cue is synthesized. | The 34-minute resume regenerated **6 of 293** clips and reused **287**, plus extracted audio and recognition results. CPU overlap was not benchmarked independently. |
| Video stream copy and streamed audio assembly | Preserves source video packets and keeps PCM assembly memory bounded as video duration grows. | The 34-minute source and dub had identical video stream hashes and **62,011** frames. Export and validation still took **58.41 s**, including full decoding for verification. |

Together, the changes reduced fresh processing on the 5:27 clip from **158.08 s to 63.98 s**, a **59.5% reduction**. The 34-minute source establishes long-video performance at **0.137× real-time factor**. Synthesis and timing was the largest measured stage on that run at **117.77 s**.

## Why this architecture fits the assignment

- **It puts GPU capacity where it matters.** Whisper and Kokoro handle neural inference, while FFmpeg and Python handle media and timing. Running the models sequentially fits the measured workload on a 6 GiB GPU and keeps each worker alive across its own stage.
- **It makes timing and recovery inspectable.** Models produce text, timestamps or audio. Python owns the cue windows, speed limit and sample positions. Each stage leaves inspectable artifacts, and atomic writes, hashes and job locks support safe resume. A wording fix can regenerate one cue instead of the whole soundtrack.
- **It keeps the output verifiable.** The final file preserves the original video stream, replaces the source soundtrack with one English track and is checked before publication. Assembly enforces the planned cue windows, and export validation checks the encoded media. Translation fidelity, voice naturalness and alignment to the original speech still need listening review.
- **It keeps the default simple and the alternatives available.** Medium stayed the default because Large-v3 took **22.53 s** on the short translation experiment and still made consequential errors. IndicTrans2 improved some passages and introduced other errors, so it remains optional. Fast mode saves a recognition pass at the cost of native text for review. Standard mode keeps that text. Diarization can assign distinct voices to different speakers. The 34-minute benchmark used one voice, and simultaneous speech still requires review because diarization does not separate mixed voices.

The two-hour run completed in **10:08.47** of measured program time across the initial pass and two resumes. Both submission runs verify media delivery. Bilingual quality and multi-speaker performance remain unmeasured. [Benchmark results](BENCHMARK.md)
