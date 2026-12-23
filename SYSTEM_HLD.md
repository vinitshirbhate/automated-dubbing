# Optimized video dubbing system

The [full Excalidraw architecture](SYSTEM_ARCHITECTURE.excalidraw) shows the system boundaries, data flow, job storage and design decisions. The [compact Excalidraw pipeline](OPTIMIZED_PIPELINE.excalidraw) shows the processing stages and media flow.

## 1. Purpose and scope

The system turns one YouTube recording into an English-dubbed video. It keeps the original video stream, replaces the source audio with a timed English soundtrack, and verifies the export before publishing it. The design target is a single Windows workstation with a 6 GiB RTX 3060 and a local uv environment.

This design covers the submission profile. Faster-Whisper Medium translates directly into English on CUDA with batch 4 and beam 5. Kokoro ONNX synthesizes one English voice on CUDA. Translation and synthesis run locally after the download and initial model setup. The standard review workflow, alternate translators and optional speaker diarization are described in the [architecture and file guide](ARCHITECTURE.md).

## 2. System architecture

```mermaid
flowchart TB
    User["Operator<br/>YouTube URL, output path, run options"]
    YouTube["YouTube"]
    subgraph Workstation["Local Windows workstation"]
        CLI["Python CLI and job orchestrator"]
        Ingest["Ingest<br/>yt-dlp, FFprobe, FFmpeg"]
        Cues["Cue planner<br/>Group English words and size timing windows"]
        Track["Audio renderer<br/>Fit clips and assemble 24 kHz soundtrack"]
        Export["FFmpeg export and verification<br/>Copy video, encode English AAC, validate draft"]
        Job[("Local job folder<br/>Media, checkpoints, corrections and metrics")]
        subgraph GPU["RTX 3060 GPU · workers run sequentially"]
            Whisper["Faster-Whisper Medium<br/>Direct English translation"]
            Kokoro["Kokoro ONNX<br/>English speech synthesis"]
        end
        Final["Verified English MP4"]
    end
    User --> CLI
    CLI --> Ingest
    YouTube -->|"Source video and audio"| Ingest
    Ingest -->|"16 kHz mono WAV"| Whisper
    Ingest -->|"Source pause ranges"| Cues
    Ingest -->|"Original video stream"| Export
    Whisper -->|"English words and timestamps"| Cues
    Cues -->|"English text and voice"| Kokoro
    Cues -->|"Start times and timing windows"| Track
    Kokoro -->|"24 kHz PCM clips"| Track
    Track -->|"Timed PCM soundtrack"| Export
    Export --> Final
    CLI -. "Settings and progress" .-> Job
    Cues -. "Draft cues and edits" .-> Job
    Track -. "Clip checkpoints" .-> Job
    Export -. "Output hash and run metrics" .-> Job
```

| Component | Input and output | Design rationale |
| --- | --- | --- |
| Ingest | YouTube URL → local source media, audio timeline offset and 16 kHz mono WAV | Source video packets remain available for stream copy. The audio offset lets the planner map speech to the video clock. |
| Translation | Source WAV → timestamped English words | One Whisper pass supplies both English text and approximate timings. The Whisper worker exits before the synthesis worker loads. |
| Cue planning | English words and source pauses → ordered text cues and timing windows | Timing decisions are inspectable and editable. Nearby short cues can share a larger window when the pause and speaker rules allow it. |
| Synthesis and assembly | Cue text and voice → 24 kHz clips → one timed soundtrack | A persistent Kokoro session reuses the model for each cue. CPU timing checks can overlap with synthesis. Assembly places each clip at its start sample and fills gaps with silence. |
| Export | Source video and timed soundtrack → verified English MP4 | FFmpeg copies the H.264 stream on the benchmark input, encodes AAC, and checks that the output decodes. The verifier compares decoded audio against the planned soundtrack and checks the English stream and its duration. |

## 3. Recovery and publication

```mermaid
flowchart TD
    A["Start or resume job"] --> B["Check cached source and recognition artifacts on resume"]
    B --> C["Generate timed English cues and apply matching edits"]
    C --> D["Restore matching clips or synthesize missing and changed cues"]
    D --> E{"All cues ready and within timing limits?"}
    E -->|"No"| F["Save cue status and stop before export"]
    F --> G["Operator edits flagged cue text"]
    G -->|"Resume"| A
    E -->|"Yes"| H["Assemble soundtrack and mux temporary output"]
    H --> I{"Export verification passed?"}
    I -->|"Yes"| J["Publish output and record benchmark metrics"]
    I -->|"MP4 media error"| K["Mux and verify MKV fallback"]
    K -->|"Passed"| J
    K -->|"Failed"| L["Report failure"]
    I -->|"Other error"| L
```

- **Checkpoints.** The job lock gives one process ownership of a video job. The manifest and clip records store input fingerprints and artifact hashes so resume can validate saved work. A cue edit or voice change invalidates the corresponding clips.
- **Timing limits.** The fitter can trim quiet margins and speed up a clip by at most 1.10×. Unresolved timing problems block publication. The operator can update `corrections.json` against the exact draft cue and run again with `--resume` using the same voice and options. Use `--fast` without `--raw` to apply corrections.
- **GPU failures.** Whisper can retry CUDA out-of-memory errors with a smaller batch. The submission profile explicitly requests CUDA for both inference stages so an unavailable GPU provider surfaces as a failure.
- **Export failures.** The job verifies a temporary export before publishing it. An MP4 media error can trigger a verified MKV fallback. The CLI reports an error if neither export can be verified.
- **Observability.** Terminal progress, stage timings, sampled peak GPU memory, cache hits and warnings provide a record of what ran. The translation draft, final cue records and clip checkpoints support investigation of specific timestamps.

## 4. Performance and tradeoffs

| Workload | Measured result |
| --- | --- |
| 5:27 development video, fresh runs with models installed | **158.08 s → 63.98 s**, a **59.5%** reduction. |
| 34:27 submission video, first pass plus verified resume | **283.77 s** of program time including download and export verification, or **7.28× real time**. |
| 34:27 submission video, resource use and recovery | **2,034 MiB** sampled peak device GPU memory. **287** cached clips reused and **6** regenerated after manual timing edits. |
| 34:27 submission video, final output | **293** ready cues with zero timing warnings, exactly one English AAC track and all **62,011** original video frames. An independent stream hash comparison confirmed the video packets were preserved. |
| 2:00:51 submission video, first pass plus two resumes | **608.47 s** of measured processing time, or **11.92× real time**. The verified export kept all **181,280** original video frames and contained **1,186** ready cues. |

The strongest improvements came from removing the native transcription pass and accelerating synthesis. Sequential workers fit the available GPU budget, while per-cue recovery keeps small corrections from triggering another full translation and synthesis pass. For the 34-minute workload, synthesis and timing remained the largest measured stage at **117.77 s**, followed by export and verification at **58.41 s**. [Full benchmark and timing methodology](BENCHMARK.md)

Fast mode trades the native transcript for lower latency. Both submission times exclude manual editing. The benchmarks verify media delivery and cue timing against plan. Bilingual translation fidelity, voice naturalness and multi-speaker accuracy still require separate evaluation.
