# Automated video dubbing

Dub one YouTube recording into English from PowerShell. The program keeps the video stream, replaces all source audio with one English track, and verifies the result before publishing it. Use videos you have permission to process.

See the [architecture and file guide](ARCHITECTURE.md) for the project map, optimization results and design tradeoffs.
See the [optimized pipeline high-level design](SYSTEM_HLD.md) for system boundaries, GPU execution, recovery and publication.

## Run in this workspace

Start in `E:\project\videodubbing`. The project uses uv, Python 3.11, FFmpeg, FFprobe and either Deno or Node.js. The interpreter, packages, weights and job files can all stay inside this folder.

The default translator is multilingual Whisper Medium. It translates the audio directly into English on this computer. No Gemini key or IndicTrans2 installation is required. Run this example with the prepared environment.

Run without arguments to paste a YouTube link, choose an output file and select the fast or review workflow.

```powershell
.\.venv\Scripts\python.exe main.py
```

Interactive runs show a Rich progress display with elapsed time per stage, download progress by stream, completed synthesis cues and reused clips. Stages without a measurable percentage show activity while they run. Use `--plain` for line-by-line logs. Redirected output uses plain logs automatically.

```powershell
.\.venv\Scripts\python.exe main.py "https://youtu.be/9kvItuiSh2I" --raw --voice af_sky --resume --output dub.mp4
```

For a fresh checkout, run the following first. Omit `--extra cuda` for CPU-only installation. The Windows CUDA extra supplies the cuBLAS and cuDNN DLLs used by Faster-Whisper. An NVIDIA driver is required for GPU execution.

```powershell
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
$env:UV_PYTHON_BIN_DIR = "$PWD\.uv-bin"
$env:TEMP = "$PWD\.tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force .tmp | Out-Null
uv sync --managed-python --locked --extra cuda
```

The first run downloads the video and missing model weights. Local inference can run offline once cached. Only the optional `--translator gemini` path sends text, context, IDs and timing budgets to Gemini, including prior wording for rewrites. That option requires `GEMINI_API_KEY` in the environment and can incur API charges.

## Optional FastAPI server

The [React frontend](frontend/README.md) uses this server to submit links, follow job progress, and download verified dubs.

Install the API dependencies and start the server from the project directory. Omit `--extra cuda` for a CPU-only installation. See the next section for Kokoro CUDA setup.

```powershell
uv sync --managed-python --locked --extra api --extra cuda
.\.venv\Scripts\python.exe -m uvicorn dubbing.api:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs), or submit a job from PowerShell.

```powershell
$api = "http://127.0.0.1:8000"
$job = Invoke-RestMethod "$api/jobs" -Method Post -ContentType "application/json" `
  -Body (@{ url = "https://youtu.be/9kvItuiSh2I"; resume = $true } | ConvertTo-Json)
$state = Invoke-RestMethod "$api/jobs/$($job.id)"
$state
# Once status is complete
Invoke-WebRequest "$api$($state.output_url)" -OutFile "downloaded-dub.mp4"
```

| Route | Purpose |
| --- | --- |
| `POST /jobs` | Returns HTTP 202 with a job ID. Requires `url`. Optional fields are `model`, `device`, `tts_device`, `fast` and `resume`. |
| `GET /jobs/{id}` | Shows queued, running, complete or failed status. During processing it reports the current stage and progress where measurable. |
| `GET /jobs/{id}/output` | Downloads the verified export. Returns HTTP 409 until an output is available. |

Jobs use Whisper Medium with fast mode by default. One job runs at a time per server process. Keep Uvicorn at its default of one worker and bind to localhost for this unauthenticated API. Job IDs and queue state are kept in memory. Exports and pipeline checkpoints stay on disk, and a new request with `resume: true` can reuse compatible checkpoints after a restart.

## Optional GPU and Hindi translation runtimes

After installing the Windows CUDA extra and setting the project-local uv directories above, install CUDA 12 ONNX Runtime into its own directory. This keeps the two ONNX Runtime builds from overwriting each other.

```powershell
uv pip install --python .venv\Scripts\python.exe --target .runtime/ort-cuda --no-deps onnxruntime-gpu==1.21.1 nvidia-cuda-runtime-cu12==12.6.77 nvidia-cufft-cu12==11.3.0.4
uv pip install --python .venv\Scripts\python.exe --target .runtime/indic sentencepiece==0.2.1
```

The second command enables the optional Hindi route. Its first use downloads the pinned [IndicTrans2 checkpoint](https://huggingface.co/adalat-ai/ct2-rotary-indictrans2-indic-en-dist-200M). Pair it with Turbo using `--translator indic --model large-v3-turbo`.

## Options

| Option | Behavior |
| --- | --- |
| `--model medium` | Default for this Hindi recording. Try `small` for speed or `large-v3` for quality. [Whisper Turbo](https://github.com/openai/whisper#command-line-usage) is for transcription only. |
| `--translator whisper` | Local direct translation by default. Use `indic` for Hindi or `auto` to route Hindi through IndicTrans2 and other languages through Whisper. The `gemini` route requires an API key. |
| `--raw` | Store an isolated Whisper run under `raw/`, ignore manual corrections and join clauses across spurious translated pauses if the source keeps speaking. Omit this flag for the editable phrase workflow. |
| `--device auto` | Prefer CUDA if available. Automatic fallback to CPU for recognized GPU failures. Use `cpu` or `cuda` to require a specific device. |
| `--tts-device auto` | Use CUDA for Kokoro when available. Use `cuda` to require it or `cpu` for CPU inference. |
| `--fast` | Use a single Whisper translation pass and its English timings. Writes to a separate job folder without a native transcript. Add `--raw` to ignore corrections. |
| `--batch-size 8 --beam-size 3` | Try different decoding settings. Defaults are batch 4 and beam 5. Beam size can change the translation. |
| `--language hi` | Override automatic detection, for example with `hi`, `fr` or `de`. Check low-confidence detections in the transcript. |
| `--voice af_heart` | Single English Kokoro preset. Defaults to `af_sky` for `--raw` and `af_heart` otherwise. |
| `--gemini-model` | Override `GEMINI_MODEL` or the default `gemini-2.5-flash` with an available Flash model that supports structured responses. |
| `--partition-seconds 300` | Checkpoint recognition near five-minute intervals. Native batched recognition is the default. |
| `--resume` | Check existing hashes and reuse verified source, recognition, translations and speech clips. Assembly and output verification run again. |
| `--overwrite` | Explicitly authorize replacement of an existing final output, including the MKV fallback. |
| `--speakers auto` | Optional Community-1 diarization. Requires additional setup below. |

For a quick CUDA dub, use `--fast --raw --device cuda --tts-device cuda`. The fast path uses source silence to extend timing windows and combine some short adjacent cues. The standard path provides the native transcript and source-to-English alignment for review.

For a longer recording, start with an audition and benchmark before choosing a model.

```powershell
.\.venv\Scripts\python.exe main.py "$url" --model medium --partition-seconds 300 --output final.mp4 --resume
```

## Project layout

Run `main.py` for dubbing or `python -m dubbing.benchmark` to compare models. The CLI and benchmark share the same pipeline modules.

```text
dubbing/
    cli.py            Command-line options and environment setup
    pipeline.py       Stage coordination and recovery
    benchmark.py      Model comparison
    core/             Shared records, storage and reporting
    media/            YouTube download, FFmpeg and export checks
    transcription/    Whisper, partitions, speakers and phrase grouping
    translation/      Direct alignment and optional Gemini batches
    synthesis/        Kokoro, clip rendering and timeline assembly
tests/
    unit/             Logic and provider tests
    integration/      FFmpeg and model smoke tests
docs/                 Assignment, requirements and architecture
```

## How it works

1. [CLI](dubbing/cli.py) checks the URL, output and credentials. [Pipeline](dubbing/pipeline.py) owns job state. [Ingest](dubbing/media/ingest.py) downloads with yt-dlp and [media](dubbing/media/ffmpeg.py) probes streams and extracts 16 kHz mono PCM.
2. [Recognition](dubbing/transcription/whisper.py) runs Faster-Whisper with Silero VAD, beam size 5 and word timestamps in a child process. GPU batches step down from 4 to 2 to 1 on memory pressure. [Partitions](dubbing/transcription/partitions.py) uses pauses or a second of context and restores the audio offset.
3. [Speakers](dubbing/transcription/speakers.py) optionally labels words before [phrases](dubbing/transcription/phrases.py) groups them at pauses, punctuation and speaker changes. Timings stay in Python.
4. Whisper runs `task="translate"` on the audio. The separate native transcript provides timing and review context. [Direct alignment](dubbing/translation/direct.py) pairs phrases by time because languages can reorder words. The phrase pairs are approximate. English inputs reuse recognition. The optional [Gemini route](dubbing/translation/batches.py) instead translates batches of 20 source phrases.
5. [Speech](dubbing/synthesis/kokoro.py) keeps one local Kokoro-82M ONNX worker alive. [Render](dubbing/synthesis/render.py) fits each clip using [timing](dubbing/synthesis/timing.py). Borrow at most 250 ms while preserving 100 ms of the next pause. Cap FFmpeg atempo at 1.10× and remeasure. Only Gemini can request two shorter translations. A failed fit keeps the complete clip and blocks export for review.
6. Place clips at absolute 24 kHz sample positions, including ending silence. [Export](dubbing/media/export.py) stream-copies the video, encodes English AAC, probes tracks and decodes the result. It checks the duration gap, clipping and missing speech energy. MP4 failures trigger an MKV attempt. Use the printed output path.

## Inspect and recover

The CLI prints a job directory under `jobs/<video-id>/<source-hash>/`. Treat its contents as private. Use the same URL and `--resume` after interruption. Keep the same options for maximum reuse. The default job directory is shared by runs on the same source. Preserve an earlier review record before switching models.

- `transcript.jsonl` contains source phrases and global times. `recognition/` contains the original partition hypotheses.
- `translations.jsonl` pairs each line with English, voice, attempts, measured samples, tempo, status and review notes. `clips/` stores WAVs and per-clip checkpoints. `batches/` stores validated translations.
- `manifest.json` records settings and artifact hashes. `metrics.json` appends one record per attempt, including elapsed time, retries, cache hits and warnings. Early failures are logged one directory above the job. Stage times overlap. GPU peak is sampled device-wide every three seconds. Real-time factor is wall time divided by source duration.
- If a line is too long, listen to its WAV and create `corrections.json` in the printed job directory. Key each entry by line ID and provide a concise `english_text`. For `--fast`, copy the exact draft English from `transcript.jsonl` into `original_english_text`. For standard mode, copy the exact native `source_text`. Resume without `--raw` and keep the same voice to reuse untouched clips. Resume checks edits against the same timing limit.

```json
{
  "L00001": {
    "source_text": "Bonjour, je suis Marie.",
    "english_text": "Hi, I'm Marie."
  }
}
```

For a boundary mismatch, retry with `--partition-seconds 0` and inspect the new transcript. For unresolved overlaps, check speaker assignments or explicitly choose single-speaker mode. No model here separates simultaneous voices, clones a voice or recovers background music.

For optional speaker labels, obtain Community-1 access, set `HF_TOKEN`, then run `uv sync --managed-python --locked --extra cuda --extra speakers`. Use `--speakers auto` without `--voice`. The recording is analyzed once. Review `turns.jsonl` and edit `voices.json` to reassign English presets. Resume regenerates changed voices. Ties, gaps and simultaneous turns require review.

## Verification

See the [Hindi recording benchmark](BENCHMARK.md) for measured times, translation errors and the difference between the unedited and reviewed versions.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check dubbing tests main.py
```

The optional one-minute tests use synthetic English and French dialogue, real Whisper Small, Kokoro, FFmpeg and a deterministic translation provider. Each exports twice to exercise recovery. The tests require cached Small and Kokoro assets. Set `$env:RUN_MODEL_SMOKE = "1"` before pytest. Set `$env:SMOKE_DEVICE = "cuda"` to require the GPU.

To benchmark direct English translation on the complete recording, use the downloaded source file. Omit `--full` to cap the sample at five minutes. Use `--task transcribe` for the separate Small, Medium and Turbo recognition comparison.

```powershell
.\.venv\Scripts\python.exe -m dubbing.benchmark "jobs/<video-id>/<source-hash>/source.mp4" --device cuda --full
```

Compare transcripts and metrics under `jobs/benchmarks/`. The benchmark times each Whisper task including model loading, after audio extraction. Full dubbing also runs the native transcription pass, speech synthesis and verified export. Review names, numbers, missing words and timing by ear.

For the assignment, process the selected 30-minute and two-hour recordings separately. Follow [PRD section 08](docs/Video_Dubbing_PRD.md) for twelve 15-second bilingual checks per recording, all flagged lines and the ending. Record actual fresh-run times, source URLs and reviewed output links. The PDF also calls for a two-minute walkthrough. Show a before-and-after excerpt, one difficult timing decision, the pipeline and both measured results.
