---
title: VibeVoice ASR
emoji: 🎙️
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Long-form ASR with speaker diarization and timestamps
suggested_hardware: zero-a10g
models:
  - microsoft/VibeVoice-ASR
tags:
  - automatic-speech-recognition
  - speaker-diarization
  - transcription
  - long-form-audio
---

# 🎙️ VibeVoice-ASR demo

A Gradio demo for [**microsoft/VibeVoice-ASR**](https://huggingface.co/microsoft/VibeVoice-ASR) —
a 7B unified speech-to-text model that transcribes up to **60 minutes of audio in a single
pass**, jointly performing recognition, speaker diarization and timestamping. The output is
structured: **who** said **what**, and **when**.

## What this demo does

- **Upload or record audio**, get a speaker-coloured transcript with timestamps.
- **Hotwords**: paste names, acronyms or background context to bias recognition toward
  domain-specific terms. The included `demo3-hotwords.wav` example shows the difference —
  run it once with the hotwords box empty, then again with `VibeVoice` in it.
- **Exports**: download the transcript as structured **JSON** or as an **SRT** subtitle file.
- **Raw output**: the model's unparsed generation is available in an accordion, for when
  the JSON parse fails on a truncated generation.

## Why single-pass matters

Conventional pipelines chain a chunked ASR model, a separate diarizer, and forced alignment,
then stitch the pieces back together. VibeVoice-ASR fits an hour of audio inside a 64K
context and decodes it as one document, so speaker identity and semantic context stay
consistent across the whole recording instead of resetting at every chunk boundary.

50+ languages, no language flag required, with code-switching handled natively within and
across utterances.

## Hardware

The model is ~7B parameters and runs in bfloat16, so it needs roughly **16 GB of VRAM**.
This Space is written for **ZeroGPU** (`spaces.GPU`) and requests a GPU slot sized to the
length of the submitted audio, capped by `MAX_GPU_SECONDS`. It also runs unmodified on
dedicated GPU hardware, and will fall back to CPU float32 if no GPU is present — which is
far too slow to be usable, but is handy for import-level smoke tests.

The first request downloads model weights (~15 GB) and will take several minutes.

## Configuration

Set these as Space variables to tune behaviour without editing code:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_ID` | `microsoft/VibeVoice-ASR` | Model checkpoint to load |
| `MAX_GPU_SECONDS` | `600` | Upper bound on a requested ZeroGPU slot |
| `MAX_AUDIO_MINUTES` | `60` | Reject longer uploads before spending a GPU slot |

## Running locally

```bash
pip install -r requirements.txt   # needs ffmpeg on the system (see packages.txt)
python app.py
```

## Notes and limits

- Very long audio generates a very long JSON document. If the transcript looks truncated,
  raise **Max new tokens** under *Generation settings*.
- Temperature `0` (greedy) is the right default for transcription; sampling is exposed
  mainly for experimentation.
- Transcripts are model output and will contain errors, including on speaker attribution.
  Verify anything that matters.

## Credits

Model, inference code and demo audio clips come from
[microsoft/VibeVoice](https://github.com/microsoft/VibeVoice), MIT licensed.
Technical report: [arXiv:2601.18184](https://arxiv.org/pdf/2601.18184).
