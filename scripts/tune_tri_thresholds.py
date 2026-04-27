from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from app.pipeline import EmotionConsistencyPipeline
from app.schemas import AnalyzeRequest
from app.settings import settings


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tune tri-state thresholds for [Arousal, Valence] outputs.")
    p.add_argument("--index-json", type=Path, default=Path("data/msp_podcast_sample/index.json"))
    p.add_argument("--n-samples", type=int, default=30, help="Evaluation sample count (will cycle index if needed).")
    p.add_argument("--out-report", type=Path, default=Path("data/msp_podcast_sample/tri_threshold_tuning_report.json"))
    return p.parse_args()


def tri_from_dim(x_1_7: float) -> int:
    # Fixed-threshold GT on MSP 1..7 dimensions.
    if x_1_7 < 3.5:
        return -1
    if x_1_7 > 4.5:
        return 1
    return 0


def cycle_rows(rows: list[dict], n: int) -> list[dict]:
    if not rows:
        return []
    out = []
    i = 0
    while len(out) < n:
        out.append(rows[i % len(rows)])
        i += 1
    return out


def tri_0100(v: float, low: float, high: float) -> int:
    if v <= low:
        return -1
    if v >= high:
        return 1
    return 0


def build_eval_rows(rows: list[dict]) -> list[dict]:
    pipe = EmotionConsistencyPipeline()
    out_rows: list[dict] = []
    for i, r in enumerate(rows):
        emo_act = r.get("EmoAct")
        emo_val = r.get("EmoVal")
        if emo_act is None or emo_val is None:
            continue

        req = AnalyzeRequest(
            utterance_id=f"tune_{i:04d}",
            transcript=(r.get("transcription") or "").strip(),
            user_id="tune_user",
            audio_file_path=r["wav_path"],
            language="en",
        )
        out = pipe.infer(req)

        a = out.audio_scores
        t = out.text_scores
        c = out.context_scores

        audio_arousal_0_100 = 0.55 * a.arousal + 0.45 * a.tension
        audio_valence_0_100 = 0.65 * a.stability + 0.35 * (100 - a.tension)
        context_arousal_0_100 = 0.7 * (100 - t.text_certainty) + 0.3 * t.denial_strength
        context_valence_0_100 = t.text_valence - 25.0 * c.contradiction

        out_rows.append(
            {
                "gt_a": tri_from_dim(float(emo_act)),
                "gt_v": tri_from_dim(float(emo_val)),
                "audio_arousal_0_100": audio_arousal_0_100,
                "audio_valence_0_100": audio_valence_0_100,
                "context_arousal_0_100": context_arousal_0_100,
                "context_valence_0_100": context_valence_0_100,
            }
        )
    return out_rows


def metrics_for_thresholds(
    rows: list[dict],
    aa_low: float,
    aa_high: float,
    av_low: float,
    av_high: float,
    ca_low: float,
    ca_high: float,
    cv_low: float,
    cv_high: float,
) -> dict[str, float]:
    n = 0
    audio_pair_ok = 0
    context_pair_ok = 0
    for r in rows:
        gt_a = r["gt_a"]
        gt_v = r["gt_v"]
        audio_pred = [
            tri_0100(r["audio_arousal_0_100"], aa_low, aa_high),
            tri_0100(r["audio_valence_0_100"], av_low, av_high),
        ]
        context_pred = [
            tri_0100(r["context_arousal_0_100"], ca_low, ca_high),
            tri_0100(r["context_valence_0_100"], cv_low, cv_high),
        ]
        if audio_pred[0] == gt_a and audio_pred[1] == gt_v:
            audio_pair_ok += 1
        if context_pred[0] == gt_a and context_pred[1] == gt_v:
            context_pair_ok += 1
        n += 1

    if n == 0:
        return {"n": 0, "audio_pair_acc": 0.0, "context_pair_acc": 0.0, "avg_pair_acc": 0.0}
    audio_acc = audio_pair_ok / n
    context_acc = context_pair_ok / n
    return {
        "n": n,
        "audio_pair_acc": round(audio_acc, 4),
        "context_pair_acc": round(context_acc, 4),
        "avg_pair_acc": round((audio_acc + context_acc) / 2.0, 4),
    }


def main() -> None:
    args = parse_args()
    rows_all = json.loads(args.index_json.read_text(encoding="utf-8"))
    rows = cycle_rows(rows_all, args.n_samples)
    if not rows:
        raise RuntimeError(f"No rows in {args.index_json}")

    eval_rows = build_eval_rows(rows)
    baseline = metrics_for_thresholds(
        eval_rows,
        settings.audio_arousal_low,
        settings.audio_arousal_high,
        settings.audio_valence_low,
        settings.audio_valence_high,
        settings.context_arousal_low,
        settings.context_arousal_high,
        settings.context_valence_low,
        settings.context_valence_high,
    )

    lows = [25.0, 30.0, 35.0, 40.0, 45.0, 50.0]
    highs = [50.0, 55.0, 60.0, 65.0, 70.0, 75.0]

    best_audio = None
    for aa_l, aa_h, av_l, av_h in itertools.product(lows, highs, lows, highs):
        if not (aa_l < aa_h and av_l < av_h):
            continue
        m = metrics_for_thresholds(
            eval_rows,
            aa_l,
            aa_h,
            av_l,
            av_h,
            settings.context_arousal_low,
            settings.context_arousal_high,
            settings.context_valence_low,
            settings.context_valence_high,
        )
        rec = {
            "thresholds": {
                "audio_arousal_low": aa_l,
                "audio_arousal_high": aa_h,
                "audio_valence_low": av_l,
                "audio_valence_high": av_h,
            },
            "metrics": m,
        }
        if best_audio is None or rec["metrics"]["audio_pair_acc"] > best_audio["metrics"]["audio_pair_acc"]:
            best_audio = rec

    best_context = None
    for ca_l, ca_h, cv_l, cv_h in itertools.product(lows, highs, lows, highs):
        if not (ca_l < ca_h and cv_l < cv_h):
            continue
        m = metrics_for_thresholds(
            eval_rows,
            best_audio["thresholds"]["audio_arousal_low"],
            best_audio["thresholds"]["audio_arousal_high"],
            best_audio["thresholds"]["audio_valence_low"],
            best_audio["thresholds"]["audio_valence_high"],
            ca_l,
            ca_h,
            cv_l,
            cv_h,
        )
        rec = {
            "thresholds": {
                "context_arousal_low": ca_l,
                "context_arousal_high": ca_h,
                "context_valence_low": cv_l,
                "context_valence_high": cv_h,
            },
            "metrics": m,
        }
        if best_context is None or rec["metrics"]["context_pair_acc"] > best_context["metrics"]["context_pair_acc"]:
            best_context = rec

    best = {
        "thresholds": {
            **best_audio["thresholds"],
            **best_context["thresholds"],
        },
        "metrics": metrics_for_thresholds(
            eval_rows,
            best_audio["thresholds"]["audio_arousal_low"],
            best_audio["thresholds"]["audio_arousal_high"],
            best_audio["thresholds"]["audio_valence_low"],
            best_audio["thresholds"]["audio_valence_high"],
            best_context["thresholds"]["context_arousal_low"],
            best_context["thresholds"]["context_arousal_high"],
            best_context["thresholds"]["context_valence_low"],
            best_context["thresholds"]["context_valence_high"],
        ),
    }
    report = {
        "note": "GT built from EmoAct/EmoVal fixed thresholds (<3.5=-1, >4.5=1, else 0).",
        "n_samples": baseline["n"],
        "baseline_thresholds": {
            "audio_arousal_low": settings.audio_arousal_low,
            "audio_arousal_high": settings.audio_arousal_high,
            "audio_valence_low": settings.audio_valence_low,
            "audio_valence_high": settings.audio_valence_high,
            "context_arousal_low": settings.context_arousal_low,
            "context_arousal_high": settings.context_arousal_high,
            "context_valence_low": settings.context_valence_low,
            "context_valence_high": settings.context_valence_high,
        },
        "baseline_metrics": baseline,
        "best": best,
        "search_note": "audio thresholds optimized for audio_pair_acc; context thresholds optimized for context_pair_acc",
    }

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved: {args.out_report}")


if __name__ == "__main__":
    main()
