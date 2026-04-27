from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class FusionOutput:
    credibility_risk: int
    risk_level: str
    confidence: int
    uncertainty: int
    fusion_mode: str


class FusionEngine:
    def __init__(self, xgb_model_path: Path | None = None) -> None:
        self._xgb = None
        if xgb_model_path is None:
            return
        if not xgb_model_path.exists():
            return
        try:
            import xgboost as xgb

            model = xgb.Booster()
            model.load_model(str(xgb_model_path))
            self._xgb = model
        except Exception:
            self._xgb = None

    @staticmethod
    def _risk_level(score: int) -> str:
        if score < 25:
            return "Low"
        if score < 50:
            return "Mild"
        if score < 75:
            return "Moderate"
        return "High"

    def predict(
        self,
        audio_scores: dict[str, int],
        text_scores: dict[str, int],
        consistency_scores: dict[str, int],
        context_contradiction: float = 0.0,
        audio_quality: int = 100,
        has_transcript: bool = True,
        has_context: bool = True,
        baseline_ready: bool = True,
        utterance_short: bool = False,
    ) -> FusionOutput:
        def _confidence(mode: str) -> tuple[int, int]:
            c = int(max(0, min(100, round(0.75 * audio_quality + 0.25 * (100 - context_contradiction * 100)))))
            if mode == "rule":
                c -= 10
            if not has_transcript:
                c -= 15
            if not has_context:
                c -= 10
            if not baseline_ready:
                c -= 10
            if utterance_short:
                c -= 15
            c = int(max(0, min(100, c)))
            return c, 100 - c

        if self._xgb is not None:
            import numpy as np
            import xgboost as xgb

            try:
                features = np.array(
                    [[
                        audio_scores["arousal"],
                        audio_scores["tension"],
                        audio_scores["stability"],
                        audio_scores["hesitation"],
                        text_scores["text_valence"],
                        text_scores["certainty"],
                        text_scores["denial_strength"],
                        text_scores["evasiveness"],
                        consistency_scores["emotion_consistency"],
                        consistency_scores["certainty_consistency"],
                        consistency_scores["baseline_deviation"],
                        context_contradiction * 100.0,
                    ]],
                    dtype=float,
                )
                pred = float(self._xgb.predict(xgb.DMatrix(features))[0])
                score = int(max(0, min(100, round(pred))))
                confidence, uncertainty = _confidence("xgb")
                return FusionOutput(
                    credibility_risk=score,
                    risk_level=self._risk_level(score),
                    confidence=confidence,
                    uncertainty=uncertainty,
                    fusion_mode="xgb",
                )
            except Exception:
                pass

        # Lightweight explainable fallback fusion
        stress = 0.5 * audio_scores["tension"] + 0.2 * audio_scores["hesitation"] + 0.3 * (100 - audio_scores["stability"])
        denial = 0.8 * text_scores["denial_strength"] + 0.2 * text_scores["evasiveness"]
        inconsistency = 0.55 * (100 - consistency_scores["emotion_consistency"]) + 0.45 * (100 - consistency_scores["certainty_consistency"])
        baseline = consistency_scores["baseline_deviation"]
        contradiction = context_contradiction * 100.0

        raw_score = (
            0.26 * stress
            + 0.20 * denial
            + 0.23 * inconsistency
            + 0.18 * baseline
            + 0.13 * contradiction
        )
        # Guardrail: under poor audio quality, reduce risk aggressiveness.
        quality_factor = 0.65 + 0.35 * (max(0, min(100, audio_quality)) / 100.0)
        score = int(
            max(
                0,
                min(
                    100,
                    round(raw_score * quality_factor),
                ),
            )
        )
        confidence, uncertainty = _confidence("rule")
        return FusionOutput(
            credibility_risk=score,
            risk_level=self._risk_level(score),
            confidence=confidence,
            uncertainty=uncertainty,
            fusion_mode="rule",
        )
