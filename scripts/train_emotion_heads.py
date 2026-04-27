from __future__ import annotations

import argparse
import io
import json
import wave
from pathlib import Path
from random import Random

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from app.models.emotion_features import build_audio_head_features, build_context_head_features
from app.pipeline import EmotionConsistencyPipeline
from app.schemas import AnalyzeRequest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train emotion heads (audio/context x arousal/valence).")
    p.add_argument("--data-dir", type=Path, default=Path("data/msp_podcast_raw/data"))
    p.add_argument("--max-samples", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("models/emotion_heads"))
    p.add_argument("--out-report", type=Path, default=Path("data/msp_podcast_sample/emotion_heads_train_report.json"))
    return p.parse_args()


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
    return [sum(x[i : i + n_channels]) / n_channels for i in range(0, len(x), n_channels)], sample_rate


def tri_from_dim(x_1_7: float) -> int:
    if x_1_7 < 3.5:
        return -1
    if x_1_7 > 4.5:
        return 1
    return 0


def to_class(v: int) -> int:
    return { -1: 0, 0: 1, 1: 2 }[v]


def compute_class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=3).astype(np.float32)
    counts[counts == 0] = 1.0
    total = float(np.sum(counts))
    weights = total / (3.0 * counts)
    return weights[y]


def main() -> None:
    args = parse_args()
    shards = sorted(args.data_dir.glob("train-*.parquet"))
    if not shards:
        raise RuntimeError(f"No shards found in {args.data_dir}")

    pipe = EmotionConsistencyPipeline()
    x_audio: list[list[float]] = []
    x_ctx: list[list[float]] = []
    y_a: list[int] = []
    y_v: list[int] = []

    for s in shards:
        rows = pq.read_table(s).to_pylist()
        for r in rows:
            b = (r.get("audio") or {}).get("bytes")
            emo_act = r.get("EmoAct")
            emo_val = r.get("EmoVal")
            if not b or emo_act is None or emo_val is None:
                continue
            samples, sr = wav_bytes_to_mono_float(b)
            if not samples:
                continue
            req = AnalyzeRequest(
                utterance_id="train_head",
                transcript=(r.get("transcription") or "").strip(),
                user_id="train_head_user",
                sample_rate=sr,
                duration_seconds=len(samples) / max(1, sr),
                audio_samples=samples,
                language="en",
            )
            out = pipe.infer(req)
            a = out.audio_scores
            t = out.text_scores
            c = out.context_scores

            x_audio.append(
                build_audio_head_features(
                    {
                        "arousal": a.arousal,
                        "tension": a.tension,
                        "stability": a.stability,
                        "hesitation": a.hesitation,
                    },
                    {
                        "certainty": t.text_certainty,
                        "text_valence": t.text_valence,
                        "denial_strength": t.denial_strength,
                        "evasiveness": t.evasiveness,
                    },
                )
            )
            x_ctx.append(
                build_context_head_features(
                    {
                        "arousal": a.arousal,
                        "tension": a.tension,
                        "stability": a.stability,
                        "hesitation": a.hesitation,
                    },
                    {
                        "certainty": t.text_certainty,
                        "text_valence": t.text_valence,
                        "denial_strength": t.denial_strength,
                        "evasiveness": t.evasiveness,
                    },
                    contradiction=c.contradiction,
                )
            )
            y_a.append(to_class(tri_from_dim(float(emo_act))))
            y_v.append(to_class(tri_from_dim(float(emo_val))))
            if len(x_audio) >= args.max_samples:
                break
        if len(x_audio) >= args.max_samples:
            break

    if len(x_audio) < 200:
        raise RuntimeError(f"Not enough samples to train heads: {len(x_audio)}")

    idx = list(range(len(x_audio)))
    Random(args.seed).shuffle(idx)
    split = int(0.8 * len(idx))
    tr = idx[:split]
    te = idx[split:]

    xa = np.asarray(x_audio, dtype=np.float32)
    xc = np.asarray(x_ctx, dtype=np.float32)
    ya = np.asarray(y_a, dtype=np.int32)
    yv = np.asarray(y_v, dtype=np.int32)

    params = {
        "objective": "multi:softmax",
        "num_class": 3,
        "max_depth": 4,
        "eta": 0.08,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "eval_metric": "merror",
        "seed": args.seed,
    }

    def train_one(x_tr, y_tr):
        dtr = xgb.DMatrix(x_tr, label=y_tr, weight=compute_class_weights(y_tr))
        return xgb.train(params, dtr, num_boost_round=140)

    m_audio_a = train_one(xa[tr], ya[tr])
    m_audio_v = train_one(xa[tr], yv[tr])
    m_ctx_a = train_one(xc[tr], ya[tr])
    m_ctx_v = train_one(xc[tr], yv[tr])

    def acc(model, x_te, y_te) -> float:
        pred = model.predict(xgb.DMatrix(x_te)).astype(int)
        return float((pred == y_te).mean())

    aa = acc(m_audio_a, xa[te], ya[te])
    av = acc(m_audio_v, xa[te], yv[te])
    ca = acc(m_ctx_a, xc[te], ya[te])
    cv = acc(m_ctx_v, xc[te], yv[te])
    audio_pair = float(
        (
            (m_audio_a.predict(xgb.DMatrix(xa[te])).astype(int) == ya[te])
            & (m_audio_v.predict(xgb.DMatrix(xa[te])).astype(int) == yv[te])
        ).mean()
    )
    ctx_pair = float(
        (
            (m_ctx_a.predict(xgb.DMatrix(xc[te])).astype(int) == ya[te])
            & (m_ctx_v.predict(xgb.DMatrix(xc[te])).astype(int) == yv[te])
        ).mean()
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    m_audio_a.save_model(str(args.out_dir / "audio_arousal_xgb.json"))
    m_audio_v.save_model(str(args.out_dir / "audio_valence_xgb.json"))
    m_ctx_a.save_model(str(args.out_dir / "context_arousal_xgb.json"))
    m_ctx_v.save_model(str(args.out_dir / "context_valence_xgb.json"))

    report = {
        "n_total": len(x_audio),
        "n_train": len(tr),
        "n_test": len(te),
        "audio_arousal_acc": round(aa, 4),
        "audio_valence_acc": round(av, 4),
        "audio_pair_acc": round(audio_pair, 4),
        "context_arousal_acc": round(ca, 4),
        "context_valence_acc": round(cv, 4),
        "context_pair_acc": round(ctx_pair, 4),
        "model_dir": str(args.out_dir),
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved: {args.out_report}")


if __name__ == "__main__":
    main()
