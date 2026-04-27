from __future__ import annotations

import numpy as np


def estimate_audio_quality(samples: list[float], sample_rate: int) -> tuple[int, list[str]]:
    """Estimate reliability of audio in [0, 100] and return quality flags."""
    if not samples or sample_rate <= 0:
        return 20, ["missing_audio"]

    x = np.asarray(samples, dtype=np.float32)
    duration = x.size / sample_rate
    abs_x = np.abs(x)

    energy = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    non_silence = float(np.mean(abs_x > 0.01)) if x.size else 0.0
    clipping = float(np.mean(abs_x > 0.98)) if x.size else 1.0

    score = 100.0
    flags: list[str] = []

    if duration < 0.8:
        score -= 25
        flags.append("short_utterance")
    if energy < 0.008:
        score -= 35
        flags.append("very_low_energy")
    if non_silence < 0.25:
        score -= 20
        flags.append("too_much_silence")
    if clipping > 0.03:
        score -= 20
        flags.append("possible_clipping")

    return int(max(0, min(100, round(score)))), flags
