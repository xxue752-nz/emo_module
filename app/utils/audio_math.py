from __future__ import annotations

import numpy as np


def _safe_clip(v: float, lo: float = 0.0, hi: float = 100.0) -> int:
    return int(max(lo, min(hi, round(v))))


def normalize(v: float, src_lo: float, src_hi: float) -> float:
    if src_hi <= src_lo:
        return 0.0
    return max(0.0, min(1.0, (v - src_lo) / (src_hi - src_lo)))


def rms_energy(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def zero_crossing_rate(x: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    y = np.asarray(x, dtype=np.float32).copy()
    y[np.abs(y) < 1e-4] = 0.0
    signs = np.sign(y)
    return float(np.mean(np.abs(np.diff(signs)) > 0))


def pause_ratio(x: np.ndarray, threshold: float = 0.012) -> float:
    if x.size == 0:
        return 1.0
    dynamic = max(threshold, float(np.sqrt(np.mean(np.square(x)))) * 0.35)
    return float(np.mean(np.abs(x) < dynamic))


def estimate_pitch_hz(x: np.ndarray, sample_rate: int) -> float:
    if x.size < sample_rate // 20:
        return 0.0
    x = x - np.mean(x)
    if np.allclose(x, 0.0):
        return 0.0
    corr = np.correlate(x, x, mode="full")
    corr = corr[corr.size // 2 :]
    min_lag = max(1, int(sample_rate / 400))
    max_lag = max(min_lag + 1, int(sample_rate / 70))
    if max_lag >= corr.size:
        return 0.0
    segment = corr[min_lag:max_lag]
    if segment.size == 0:
        return 0.0
    lag = int(np.argmax(segment) + min_lag)
    if lag <= 0:
        return 0.0
    return float(sample_rate / lag)


def score_from_normalized(v: float) -> int:
    return _safe_clip(v * 100.0)
