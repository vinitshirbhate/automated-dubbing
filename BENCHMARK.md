# Hindi to English dubbing benchmark

[Source video](https://youtu.be/9kvItuiSh2I) · 327.375 seconds · NVIDIA GeForce RTX 3060 Laptop GPU · Windows · Python 3.11

## Direct translation from audio

Both models saw the same complete 16 kHz mono recording. Faster-Whisper 1.2.1 ran with CUDA INT8/FP16, beam 5, batch 4, Silero VAD and word timestamps. The task was `translate`. The elapsed column starts after extraction and includes worker startup, model loading, decoding and result handling. This is one run per model with previously downloaded weights.

| Model | Hindi probability | Setup | Decode | Elapsed | Sampled peak GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 99.07% | 2.39 s | 4.92 s | 7.61 s | 957 MiB |
| Medium | 99.32% | 4.28 s | 9.05 s | 13.69 s | 1,873 MiB |

Language probabilities describe language identification only. The GPU measurement samples the entire device every three seconds. Short peaks may be missed. The two runs do not establish translation accuracy across other Hindi videos.

## Full run with unedited English

The program downloaded the source again and reused no job checkpoints. It used the installed models. The native Hindi pass allows inspection of timings and source text. Medium translated the original audio independently. Kokoro synthesized the English with `af_sky` on CPU. No Gemini, IndicTrans2 or editorial corrections entered this run.

| Stage | Wall time |
| --- | ---: |
| Download | 20.08 s |
| Hindi recognition | 33.94 s |
| Whisper English translation | 13.34 s |
| Kokoro synthesis and timing | 80.00 s |
| Export and validation | 9.67 s |
| Other setup, extraction and assembly | 1.05 s |
| **Total** | **158.08 s** |

Real-time factor was **0.483**. The peak GPU reading was **1,953 MiB**. All 44 synthesized lines matched the original Whisper English text. Eight needed tempo correction, at most 1.10×. The automatic checks reported no warnings. They measure timing and technical integrity, not translation fidelity. The run completed within the proposed 0.50 target for this video. The two long submission videos need their own measurements.

Both outputs retained all 7,857 frames at 1920 × 1080. FFmpeg reported the same SHA-256 digest for the copied H.264 stream in the source and both exports. Each output had one English AAC track matching the 327.375-second video duration.

## Listening notes

| Time | What to check |
| --- | --- |
| 00:06 | Both models retained the September 14 date. The reference to educational institutions immediately afterward was mistranslated. |
| 02:46 | The speaker lists Fiji, the United States, Nigeria and China. Medium produced a non-country name for Fiji. Small repeatedly confused the language with India. |
| 03:03 | The speaker distinguishes an official language from a national language. Medium preserved the contrast more closely than Small. |
| 05:04 | The speaker says the student might win a prize. Medium reversed the sense. Small preserved the possibility of winning. |

Use the reviewed version for listening and the unedited version to evaluate the model. The reviewed run used `af_heart` and 44 text overrides across 47 phrases for meaning, delivery and timing. Its 73.95 seconds cover a resumed run with recognition and translation already cached. It is excluded from the fresh-run comparison.

## IndicTrans2 decision

Start with Whisper Medium for this clip. The extra latency over Small is modest compared with synthesis. Verify country names, negations and domain terms before release. If processing more Hindi material, compare a corrected Hindi transcript through [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) against the same passages. This is a proposed follow-up. IndicTrans2 was not measured here.

## CUDA and decoding experiments

The fresh Medium run with `--fast --raw --device cuda --tts-device cuda` completed in **63.98 s** with zero job cache hits. It used the same source and default batch 4 and beam 5. Model weights were already installed in both runs.

| Stage | Original | Optimized |
| --- | ---: | ---: |
| Download | 20.08 s | 18.28 s |
| Native Hindi transcription | 33.94 s | Skipped |
| Direct English translation | 13.34 s | 13.34 s |
| Kokoro synthesis and timing | 80.00 s | 21.75 s |
| Export verification | 9.67 s | 9.39 s |
| Total including other processing | 158.08 s | 63.98 s |

The optimized export took **59.5% less time** and had a real-time factor of **0.195**. ONNX Runtime reported the CUDA provider for Kokoro. Peak GPU use was **1,853 MiB** sampled device-wide. It exported 40 English cues with zero timing warnings. Short cues were combined based on source pauses, so the synthesis stage includes both the device change and a different cue count. The native-transcript workflow still runs both Whisper tasks, with one model load in a shared worker.

The sequential Medium sweep used the same original recording and cached model weights. Elapsed time includes loading the worker and model.

| Batch | Beam | Translation wall time |
| ---: | ---: | ---: |
| 4 | 5 | 13.94 s |
| 8 | 3 | 10.28 s |
| 12 | 1 | 10.05 s |

All three profiles retained the wrong negation in the prize line. The production defaults remain batch 4 and beam 5.

Large-v3 took **22.53 s** and peaked at **3,165 MiB** sampled device-wide. It preserved the chance of winning a prize but rendered educational institutions as “sexual institutions” and muddled the official-language distinction. Medium stays the default.

Turbo plus the CUDA IndicTrans2 200M Hindi route took **19.7 s** for recognition and **3.9 s** for translation with a cached source. It recovered the possibility of winning a prize and used “official language,” but dropped part of the contrast with “national language” and introduced awkward substitutions. Two lines required timing review, which blocked final export. Medium plus IndicTrans2 also completed translation and had one timing overrun. IndicTrans2 remains opt-in.

## Reproduce

```powershell
.\.venv\Scripts\python.exe main.py "https://youtu.be/9kvItuiSh2I" --model medium --raw --voice af_sky --device cuda --output benchmark-repeat.mp4
.\.venv\Scripts\python.exe main.py "https://youtu.be/9kvItuiSh2I" --fast --raw --device cuda --tts-device cuda --output optimized-repeat.mp4
.\.venv\Scripts\python.exe -m dubbing.benchmark "jobs/9kvItuiSh2I/122fab5bea1b5a21/source.mp4" --device cuda --full
```

Use a new output filename for each independent run. The original command also needs `--tts-device cpu` to force CPU synthesis on a CUDA installation. If YouTube serves different media bytes, substitute the new job path printed by the CLI. The benchmark JSON records are under `jobs/benchmarks/122fab5bea1b5a21/translate-327375/`. The original run metrics are under the source job's `raw/` directory. Optimized run metrics are under `fast/`.
