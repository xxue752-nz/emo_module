from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from app.settings import settings

_MODEL_LOCK = threading.Lock()
_ASR_MODEL = None


def _load_faster_whisper():
    global _ASR_MODEL
    if _ASR_MODEL is not None:
        return _ASR_MODEL

    with _MODEL_LOCK:
        if _ASR_MODEL is not None:
            return _ASR_MODEL

        from faster_whisper import WhisperModel

        model_dir = Path(settings.asr_model_dir)
        _ASR_MODEL = WhisperModel(
            str(model_dir),
            device=settings.asr_device,
            compute_type=settings.asr_compute_type,
        )
    return _ASR_MODEL


def _resample_to_16k(samples: list[float], sample_rate: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if sample_rate <= 0 or sample_rate == 16000:
        return x
    up = 16000
    down = sample_rate
    y = resample_poly(x, up, down)
    return y.astype(np.float32, copy=False)


def transcribe(
    samples: list[float] | None = None,
    sample_rate: int = 16000,
    audio_file_path: str | None = None,
    language: str | None = None,
) -> str:
    """Transcribe local audio with faster-whisper model files."""
    if not audio_file_path:
        if sample_rate <= 0:
            return ""
        if not samples or len(samples) < max(320, int(0.2 * sample_rate)):
            return ""

    model = _load_faster_whisper()
    lang = language or settings.asr_language

    if audio_file_path:
        segments, _ = model.transcribe(
            audio_file_path,
            language=lang,
            beam_size=settings.asr_beam_size,
            vad_filter=True,
            condition_on_previous_text=False,
        )
    else:
        x = _resample_to_16k(samples or [], sample_rate=sample_rate)
        if x.size == 0:
            return ""
        segments, _ = model.transcribe(
            x,
            language=lang,
            beam_size=settings.asr_beam_size,
            vad_filter=True,
            condition_on_previous_text=False,
        )

    text = "".join(seg.text for seg in segments).strip()
    return text


def asr_loaded() -> bool:
    return _ASR_MODEL is not None
