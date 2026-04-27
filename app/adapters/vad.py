from __future__ import annotations

import numpy as np


def split_with_vad(samples: list[float], sample_rate: int) -> list[list[float]]:
    chunks, _ = split_with_vad_meta(samples, sample_rate)
    return chunks


def split_with_vad_meta(samples: list[float], sample_rate: int) -> tuple[list[list[float]], dict[str, float | int]]:
    """Split audio into speech chunks using lightweight energy VAD."""
    if not samples:
        return [], {"speech_ratio": 0.0, "num_chunks": 0, "total_speech_seconds": 0.0}

    x = np.asarray(samples, dtype=np.float32)
    if x.size < 320:
        return [samples], {
            "speech_ratio": 1.0,
            "num_chunks": 1,
            "total_speech_seconds": round(len(samples) / max(1, sample_rate), 4),
        }

    frame_len = max(160, int(0.03 * sample_rate))
    hop = max(80, int(0.01 * sample_rate))
    energies: list[float] = []
    starts: list[int] = []
    for st in range(0, max(1, len(x) - frame_len), hop):
        frame = x[st : st + frame_len]
        energies.append(float(np.sqrt(np.mean(frame * frame))))
        starts.append(st)

    if not energies:
        return [samples], {
            "speech_ratio": 1.0,
            "num_chunks": 1,
            "total_speech_seconds": round(len(samples) / max(1, sample_rate), 4),
        }

    e = np.asarray(energies, dtype=np.float32)
    threshold = float(max(0.008, np.percentile(e, 65) * 0.75))
    active = e >= threshold

    chunks: list[list[float]] = []
    seg_start = None
    for i, flag in enumerate(active):
        if flag and seg_start is None:
            seg_start = starts[i]
            continue
        if (not flag) and seg_start is not None:
            seg_end = starts[i] + frame_len
            if seg_end - seg_start > int(0.20 * sample_rate):
                chunks.append(x[seg_start:seg_end].tolist())
            seg_start = None

    if seg_start is not None:
        seg_end = len(x)
        if seg_end - seg_start > int(0.20 * sample_rate):
            chunks.append(x[seg_start:seg_end].tolist())

    final_chunks = chunks if chunks else [samples]
    total_speech_samples = sum(len(c) for c in final_chunks)
    total_samples = max(1, len(samples))
    return final_chunks, {
        "speech_ratio": round(total_speech_samples / total_samples, 4),
        "num_chunks": len(final_chunks),
        "total_speech_seconds": round(total_speech_samples / max(1, sample_rate), 4),
    }
