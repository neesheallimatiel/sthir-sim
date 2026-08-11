"""
VibeVoice-ASR demo Space.

Transcribes up to ~60 minutes of audio in a single pass and returns structured
segments with speaker IDs and timestamps (who / when / what), with optional
hotwords to bias recognition toward domain-specific terms.

Model: https://huggingface.co/microsoft/VibeVoice-ASR
Code:  https://github.com/microsoft/VibeVoice
"""

from __future__ import annotations

import html
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch

MODEL_ID = os.getenv("MODEL_ID", "microsoft/VibeVoice-ASR")
MAX_GPU_SECONDS = int(os.getenv("MAX_GPU_SECONDS", "600"))
MAX_AUDIO_MINUTES = float(os.getenv("MAX_AUDIO_MINUTES", "60"))
EXAMPLES_DIR = Path(__file__).parent / "examples"

# ZeroGPU: the `spaces` package only exists on Spaces with ZeroGPU hardware.
try:
    import spaces

    HAS_SPACES = True
except ImportError:  # local dev, or a Space on dedicated hardware
    HAS_SPACES = False

    class _SpacesShim:
        @staticmethod
        def GPU(*args, **kwargs):  # noqa: N802 - mirrors the real API
            def decorator(fn):
                return fn

            # support both @spaces.GPU and @spaces.GPU(duration=...)
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return decorator

    spaces = _SpacesShim()  # type: ignore[assignment]

USE_CUDA = HAS_SPACES or torch.cuda.is_available()
DEVICE = "cuda" if USE_CUDA else "cpu"
DTYPE = torch.bfloat16 if USE_CUDA else torch.float32


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

_MODEL = None
_PROCESSOR = None


def _pick_attention() -> str:
    """flash-attention-2 when it is actually importable, sdpa otherwise."""
    if not USE_CUDA:
        return "sdpa"
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def load_model():
    """Load the model once, lazily. Safe to call from any thread."""
    global _MODEL, _PROCESSOR
    if _MODEL is not None:
        return _MODEL, _PROCESSOR

    from vibevoice.modular.modeling_vibevoice_asr import (
        VibeVoiceASRForConditionalGeneration,
    )
    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

    print(f"Loading {MODEL_ID} on {DEVICE} ({DTYPE})...", flush=True)
    started = time.time()

    processor = VibeVoiceASRProcessor.from_pretrained(MODEL_ID)

    kwargs: dict[str, Any] = {
        "device_map": None,
        "attn_implementation": _pick_attention(),
        "trust_remote_code": True,
    }
    try:
        model = VibeVoiceASRForConditionalGeneration.from_pretrained(
            MODEL_ID, dtype=DTYPE, **kwargs
        )
    except TypeError:
        # transformers < 4.56 spells it torch_dtype
        model = VibeVoiceASRForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=DTYPE, **kwargs
        )

    model = model.to(DEVICE).eval()

    params = sum(p.numel() for p in model.parameters())
    print(
        f"Loaded {params / 1e9:.2f}B params in {time.time() - started:.1f}s "
        f"(attn={kwargs['attn_implementation']})",
        flush=True,
    )

    _MODEL, _PROCESSOR = model, processor
    return _MODEL, _PROCESSOR


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def audio_duration(path: str | None) -> float:
    """Duration in seconds, or 0.0 if it cannot be determined."""
    if not path:
        return 0.0
    try:
        import soundfile as sf

        info = sf.info(path)
        return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    try:
        import librosa

        return float(librosa.get_duration(path=path))
    except Exception:
        return 0.0


def _gpu_duration(audio_path: str | None, *_args, **_kwargs) -> int:
    """
    ZeroGPU slot length, scaled to the audio.

    Generation is roughly real-time-ish on an H200 for this model, so budget a
    little over the audio length plus a fixed cold-start allowance.
    """
    seconds = audio_duration(audio_path)
    estimate = 90 + seconds * 1.5
    return int(min(max(estimate, 90), MAX_GPU_SECONDS))


def _fmt_timestamp(seconds: Any, *, srt: bool = False) -> str:
    if not isinstance(seconds, (int, float)):
        return str(seconds)
    seconds = max(0.0, float(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if srt:
        millis = min(999, int((secs % 1) * 1000))
        return f"{int(hours):02d}:{int(minutes):02d}:{int(secs):02d},{millis:03d}"
    if hours:
        return f"{int(hours)}:{int(minutes):02d}:{secs:05.2f}"
    return f"{int(minutes):02d}:{secs:05.2f}"


_SPEAKER_COLORS = [
    "#2563eb",
    "#db2777",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#dc2626",
    "#65a30d",
]


def _speaker_color(speaker_id: Any) -> str:
    key = str(speaker_id)
    digits = "".join(c for c in key if c.isdigit())
    index = int(digits) if digits else sum(map(ord, key))
    return _SPEAKER_COLORS[index % len(_SPEAKER_COLORS)]


def render_transcript(segments: list[dict[str, Any]]) -> str:
    """Speaker-coloured HTML transcript."""
    if not segments:
        return (
            "<p style='opacity:.7'>No structured segments were parsed. "
            "The raw model output is under <em>Raw model output</em> below.</p>"
        )

    rows = []
    for seg in segments:
        speaker = seg.get("speaker_id", "?")
        color = _speaker_color(speaker)
        start = _fmt_timestamp(seg.get("start_time", ""))
        end = _fmt_timestamp(seg.get("end_time", ""))
        text = html.escape(str(seg.get("text", "")))
        rows.append(
            "<div style='display:flex;gap:12px;padding:8px 4px;"
            "border-bottom:1px solid rgba(128,128,128,.18);align-items:baseline'>"
            f"<code style='flex:0 0 auto;opacity:.65;font-size:.82em;white-space:nowrap'>"
            f"{start} → {end}</code>"
            f"<strong style='flex:0 0 auto;color:{color};white-space:nowrap'>"
            f"Speaker {html.escape(str(speaker))}</strong>"
            f"<span style='flex:1 1 auto;line-height:1.5'>{text}</span>"
            "</div>"
        )

    speakers = sorted({str(s.get("speaker_id", "?")) for s in segments})
    header = (
        f"<div style='margin-bottom:10px;opacity:.75;font-size:.9em'>"
        f"{len(segments)} segments · {len(speakers)} speaker(s): "
        + ", ".join(
            f"<span style='color:{_speaker_color(s)}'><strong>{html.escape(s)}</strong></span>"
            for s in speakers
        )
        + "</div>"
    )
    return header + "<div>" + "".join(rows) + "</div>"


def to_srt(segments: list[dict[str, Any]]) -> str:
    blocks = []
    for i, seg in enumerate(segments, start=1):
        start = seg.get("start_time")
        end = seg.get("end_time")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        speaker = seg.get("speaker_id", "?")
        text = str(seg.get("text", "")).strip()
        blocks.append(
            f"{i}\n"
            f"{_fmt_timestamp(start, srt=True)} --> {_fmt_timestamp(end, srt=True)}\n"
            f"Speaker {speaker}: {text}\n"
        )
    return "\n".join(blocks)


def _write_temp(content: str, filename: str) -> str:
    """Write into a fresh temp dir so the download keeps a meaningful name."""
    path = Path(tempfile.mkdtemp(prefix="vibevoice-asr-")) / filename
    path.write_text(content, encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #


def _gpu_task(fn):
    """
    Wrap in a ZeroGPU slot, sized per-request when the installed `spaces`
    supports a callable duration and falling back to a fixed slot when it does
    not — a decoration-time failure here would otherwise take down the Space.
    """
    if not HAS_SPACES:
        return fn
    try:
        return spaces.GPU(duration=_gpu_duration)(fn)
    except Exception as exc:
        print(f"Dynamic GPU duration unavailable ({exc}); using a fixed slot.", flush=True)
        return spaces.GPU(duration=MAX_GPU_SECONDS)(fn)


@_gpu_task
def _generate(
    audio_path: str,
    hotwords: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, list[dict[str, Any]], float]:
    model, processor = load_model()

    do_sample = temperature > 0
    inputs = processor(
        audio=audio_path,
        sampling_rate=None,
        return_tensors="pt",
        add_generation_prompt=True,
        context_info=(hotwords or "").strip() or None,
    )
    inputs = {
        k: (v.to(model.device) if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "num_beams": 1,
        "pad_token_id": processor.pad_id,
        "eos_token_id": processor.tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = float(temperature)
        generation_kwargs["top_p"] = float(top_p)

    started = time.time()
    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)
    elapsed = time.time() - started

    generated = output_ids[0, inputs["input_ids"].shape[1] :]
    raw_text = processor.decode(generated, skip_special_tokens=True)

    try:
        segments = processor.post_process_transcription(raw_text)
    except Exception as exc:  # malformed / truncated JSON
        print(f"Failed to parse structured output: {exc}", flush=True)
        segments = []

    return raw_text, segments, elapsed


def transcribe(
    audio_path: str | None,
    hotwords: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    progress=gr.Progress(track_tqdm=True),
):
    """Gradio entry point. Returns (status, html, segments, json_file, srt_file, raw)."""
    hide_files = (gr.update(value=None, visible=False),) * 2
    empty = (IDLE_TRANSCRIPT, [], *hide_files, "")

    if not audio_path:
        return ("⚠️ Upload or record some audio first.", *empty)

    seconds = audio_duration(audio_path)
    if seconds > MAX_AUDIO_MINUTES * 60:
        return (
            f"⚠️ Audio is {seconds / 60:.1f} min; this demo caps input at "
            f"{MAX_AUDIO_MINUTES:.0f} min. Trim it and try again.",
            *empty,
        )

    progress(0.05, desc="Loading model (first run downloads ~15 GB)...")
    try:
        raw_text, segments, elapsed = _generate(
            audio_path, hotwords, max_new_tokens, temperature, top_p
        )
    except torch.cuda.OutOfMemoryError:
        return (
            "❌ Out of GPU memory. Try a shorter clip.",
            *empty,
        )
    except Exception as exc:
        return (f"❌ Transcription failed: {type(exc).__name__}: {exc}", *empty)

    json_path = srt_path = None
    if segments:
        json_path = _write_temp(
            json.dumps(segments, ensure_ascii=False, indent=2), "transcript.json"
        )
        srt = to_srt(segments)
        if srt.strip():
            srt_path = _write_temp(srt, "transcript.srt")

    speed = f" ({seconds / elapsed:.1f}× real time)" if elapsed > 0 and seconds else ""
    status = (
        f"✅ {seconds / 60:.1f} min of audio → {len(segments)} segments "
        f"in {elapsed:.1f}s{speed}"
    )
    if not segments:
        status += " — structured parsing failed, see raw output"

    return (
        status,
        render_transcript(segments),
        segments,
        gr.update(value=json_path, visible=json_path is not None),
        gr.update(value=srt_path, visible=srt_path is not None),
        raw_text,
    )


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

DESCRIPTION = """
# 🎙️ VibeVoice-ASR

[**microsoft/VibeVoice-ASR**](https://huggingface.co/microsoft/VibeVoice-ASR) transcribes
up to **60 minutes** of audio in a **single pass**, jointly doing speech recognition,
speaker diarization and timestamping — so the output tells you **who** said **what**, and
**when**. 50+ languages, no language flag needed, code-switching handled natively.

Add **hotwords** (names, jargon, product terms) to bias recognition toward your domain.
"""

CSS = """
#transcript { max-height: 620px; overflow-y: auto; }
footer { visibility: hidden; }
"""

IDLE_TRANSCRIPT = (
    "<div style='padding:28px 16px;text-align:center;opacity:.55;line-height:1.6'>"
    "The transcript appears here.<br>"
    "Pick an example below or upload your own audio, then hit <strong>Transcribe</strong>."
    "</div>"
)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="VibeVoice-ASR", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            with gr.Column(scale=2):
                audio = gr.Audio(
                    label="Audio",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                hotwords = gr.Textbox(
                    label="Hotwords / context (optional)",
                    placeholder="VibeVoice, Anthropic, Qwen2.5, Dr. Nakamura",
                    lines=3,
                    info="Names, acronyms or background info to steer recognition.",
                )
                with gr.Accordion("Generation settings", open=False):
                    max_new_tokens = gr.Slider(
                        512,
                        32768,
                        value=8192,
                        step=512,
                        label="Max new tokens",
                        info="Raise for long audio — the transcript is generated as one JSON document.",
                    )
                    temperature = gr.Slider(
                        0.0,
                        1.5,
                        value=0.0,
                        step=0.05,
                        label="Temperature",
                        info="0 = greedy decoding (recommended for transcription).",
                    )
                    top_p = gr.Slider(
                        0.1, 1.0, value=1.0, step=0.05, label="Top-p (sampling only)"
                    )
                run = gr.Button("Transcribe", variant="primary", size="lg")

            with gr.Column(scale=3):
                status = gr.Markdown()
                transcript = gr.HTML(IDLE_TRANSCRIPT, elem_id="transcript")
                # hidden until there is something to download, so they don't
                # sit as two large empty drop targets on first load
                with gr.Row():
                    json_file = gr.File(
                        label="Download JSON", interactive=False, visible=False
                    )
                    srt_file = gr.File(
                        label="Download SRT", interactive=False, visible=False
                    )
                with gr.Accordion("Structured segments", open=False):
                    segments_json = gr.JSON()
                with gr.Accordion("Raw model output", open=False):
                    # no show_copy_button: it was removed in Gradio 6, and this
                    # Space should build against whatever SDK version it lands on
                    raw_output = gr.Textbox(lines=12)

        example_rows = []
        chat = EXAMPLES_DIR / "demo1-chat.mp3"
        hotword_clip = EXAMPLES_DIR / "demo3-hotwords.wav"
        if chat.exists():
            example_rows.append([str(chat), "", 8192, 0.0, 1.0])
        if hotword_clip.exists():
            example_rows.append([str(hotword_clip), "VibeVoice", 8192, 0.0, 1.0])
        if example_rows:
            gr.Examples(
                examples=example_rows,
                inputs=[audio, hotwords, max_new_tokens, temperature, top_p],
                label="Examples (the second one shows what hotwords do — try it with the box empty first)",
            )

        gr.Markdown(
            "Model and demo clips: [microsoft/VibeVoice](https://github.com/microsoft/VibeVoice) (MIT). "
            "Transcripts are generated by a model and will contain errors — check anything that matters."
        )

        run.click(
            fn=transcribe,
            inputs=[audio, hotwords, max_new_tokens, temperature, top_p],
            outputs=[status, transcript, segments_json, json_file, srt_file, raw_output],
            api_name="transcribe",
        )

    return demo


if __name__ == "__main__":
    build_demo().queue(max_size=12).launch(ssr_mode=False)
