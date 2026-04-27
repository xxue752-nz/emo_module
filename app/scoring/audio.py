from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from app.utils.audio_math import (
    estimate_pitch_hz,
    normalize,
    pause_ratio,
    rms_energy,
    score_from_normalized,
    zero_crossing_rate,
)


@dataclass
class AudioFeatureBundle:
    energy: float
    zcr: float
    pause: float
    pitch_hz: float
    speech_rate: float


FILLER_WORDS = {"uh", "um", "er", "ah", "well"}


def _word_count(text: str) -> int:
    return len(re.findall(r"[a-zA-Z']+|[\u4e00-\u9fff]+", text.lower()))


def _filler_count(text: str) -> int:
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    return sum(1 for t in tokens if t in FILLER_WORDS)


def extract_audio_features(samples: list[float], sample_rate: int, transcript: str, duration_s: float) -> AudioFeatureBundle:
    x = np.asarray(samples, dtype=np.float32)
    energy = rms_energy(x)
    zcr = zero_crossing_rate(x)
    pause = pause_ratio(x)
    pitch_hz = estimate_pitch_hz(x, sample_rate)

    duration = max(duration_s, 1e-3)
    words = _word_count(transcript)
    # Neutral fallback when transcript is unavailable or too short for rate.
    speech_rate = (words / duration) if words >= 2 else 2.8

    return AudioFeatureBundle(
        energy=energy,
        zcr=zcr,
        pause=pause,
        pitch_hz=pitch_hz,
        speech_rate=speech_rate,
    )


def score_audio(samples: list[float], sample_rate: int, transcript: str, duration_s: float) -> dict[str, int]:
    feat = extract_audio_features(samples, sample_rate, transcript, duration_s)
    filler = _filler_count(transcript)

    arousal = score_from_normalized(0.55 * normalize(feat.energy, 0.01, 0.18) + 0.45 * normalize(feat.zcr, 0.03, 0.22))
    pause_norm = normalize(feat.pause, 0.15, 0.65)
    zcr_norm = normalize(feat.zcr, 0.03, 0.22)
    if feat.pitch_hz > 0:
        pitch_norm = normalize(feat.pitch_hz, 120.0, 280.0)
        tension_norm = 0.5 * pitch_norm + 0.5 * pause_norm
    else:
        tension_norm = 0.8 * pause_norm + 0.2 * zcr_norm
    tension = score_from_normalized(tension_norm)
    stability = score_from_normalized(1.0 - (0.6 * normalize(feat.pause, 0.2, 0.75) + 0.4 * normalize(feat.zcr, 0.08, 0.3)))
    filler_norm = min(1.0, filler / 3.0)
    hesitation = score_from_normalized(
        0.58 * normalize(feat.pause, 0.15, 0.75)
        + 0.27 * normalize(1.0 / max(feat.speech_rate, 1e-6), 0.05, 0.4)
        + 0.15 * filler_norm
    )

    return {
        "arousal": arousal,
        "tension": tension,
        "stability": stability,
        "hesitation": hesitation,
    }
