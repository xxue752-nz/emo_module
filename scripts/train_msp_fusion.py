from __future__ import annotations

import argparse
import io
import json
import wave
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from app.scoring.audio import score_audio
from app.scoring.consistency import score_consistency
from app.scoring.text import score_text


NEGATIVE_EMOTIONS = {
    "angry",
    "annoyed",
    "frustrated",
    "fear",
    "disgust",
    "contempt",
    "sad",
    "depressed",
    "disappointed",
    "confused",
    "concerned",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fusion XGBoost model from MSP-Podcast shards.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/msp_podcast_raw/data"))
    parser.add_argument("--max-rows-per-shard", type=int, default=400)
    parser.add_argument("--max-shards", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-model", type=Path, default=Path("models/fusion_xgb.json"))
    parser.add_argument("--out-report", type=Path, default=Path("data/msp_podcast_sample/fusion_train_report.json"))
    return parser.parse_args()


def wav_bytes_to_mono_float(audio_bytes: bytes) -> tuple[list[float], int]:
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width == 2:
        import array

        arr = array.array("h")
        arr.frombytes(raw)
        x = [v / 32768.0 for v in arr]
    elif sample_width == 1:
        x = [(b - 128.0) / 128.0 for b in raw]
    else:
        return [], sample_rate

    if n_channels == 1:
        return x, sample_rate
    out = []
    for i in range(0, len(x), n_channels):
        out.append(sum(x[i : i + n_channels]) / n_channels)
    return out, sample_rate


def to_0_100(v_1_7: float) -> float:
    return max(0.0, min(100.0, (v_1_7 - 1.0) / 6.0 * 100.0))


def build_proxy_target(row: dict) -> float:
    act = to_0_100(float(row.get("EmoAct", 4.0)))
    val = to_0_100(float(row.get("EmoVal", 4.0)))
    dom = to_0_100(float(row.get("EmoDom", 4.0)))
    emotion = str(row.get("major_emotion", "")).lower()
    bonus = 10.0 if emotion in NEGATIVE_EMOTIONS else 0.0
    risk = 0.45 * act + 0.35 * (100.0 - val) + 0.20 * (100.0 - dom) + bonus
    return max(0.0, min(100.0, risk))


def corr(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    mx, my = mean(x), mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denx = sqrt(sum((a - mx) ** 2 for a in x))
    deny = sqrt(sum((b - my) ** 2 for b in y))
    den = denx * deny
    return 0.0 if den == 0 else num / den


def main() -> None:
    args = parse_args()
    shards = sorted(args.data_dir.glob("train-*.parquet"))[: args.max_shards]
    if not shards:
        raise RuntimeError(f"No parquet shards found in {args.data_dir}")

    x_rows: list[list[float]] = []
    y_rows: list[float] = []

    for shard in shards:
        rows = pq.read_table(shard).slice(0, args.max_rows_per_shard).to_pylist()
        for row in rows:
            audio_bytes = (row.get("audio") or {}).get("bytes")
            if not audio_bytes:
                continue
            samples, sr = wav_bytes_to_mono_float(audio_bytes)
            if not samples:
                continue
            transcript = (row.get("transcription") or "").strip()
            duration = len(samples) / max(1, sr)
            audio_scores = score_audio(samples, sr, transcript, duration)
            text_scores = score_text(transcript)
            consistency = score_consistency(audio_scores, text_scores, context_contradiction=0)
            baseline_deviation = 0
            contradiction = 0.0

            features = [
                float(audio_scores["arousal"]),
                float(audio_scores["tension"]),
                float(audio_scores["stability"]),
                float(audio_scores["hesitation"]),
                float(text_scores["text_valence"]),
                float(text_scores["certainty"]),
                float(text_scores["denial_strength"]),
                float(text_scores["evasiveness"]),
                float(consistency["emotion_consistency"]),
                float(consistency["certainty_consistency"]),
                float(baseline_deviation),
                float(contradiction * 100.0),
            ]
            target = build_proxy_target(row)
            x_rows.append(features)
            y_rows.append(target)

    if len(x_rows) < 50:
        raise RuntimeError(f"Not enough training rows: {len(x_rows)}")

    idx = list(range(len(x_rows)))
    Random(args.seed).shuffle(idx)
    split = int(0.8 * len(idx))
    train_idx = idx[:split]
    val_idx = idx[split:]

    x_np = np.asarray(x_rows, dtype=np.float32)
    y_np = np.asarray(y_rows, dtype=np.float32)

    dtrain = xgb.DMatrix(x_np[train_idx], label=y_np[train_idx])
    dval = xgb.DMatrix(x_np[val_idx], label=y_np[val_idx])

    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "eta": 0.05,
        "max_depth": 4,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "seed": args.seed,
    }
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=500,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=30,
        verbose_eval=False,
    )

    pred_train = model.predict(dtrain)
    pred_val = model.predict(dval)

    def mae(a, b):
        return float(np.mean(np.abs(a - b)))

    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    report = {
        "n_total": len(x_rows),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "shards": [str(s) for s in shards],
        "train_mae": round(mae(pred_train, y_np[train_idx]), 4),
        "val_mae": round(mae(pred_val, y_np[val_idx]), 4),
        "train_rmse": round(rmse(pred_train, y_np[train_idx]), 4),
        "val_rmse": round(rmse(pred_val, y_np[val_idx]), 4),
        "train_corr": round(corr(pred_train.tolist(), y_np[train_idx].tolist()), 4),
        "val_corr": round(corr(pred_val.tolist(), y_np[val_idx].tolist()), 4),
        "target_note": "Proxy risk from EmoAct/EmoVal/EmoDom + negative-emotion bonus.",
    }

    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.out_model))
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved model: {args.out_model}")
    print(f"saved report: {args.out_report}")


if __name__ == "__main__":
    main()
