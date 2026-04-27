from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


TRI_CLASS_TO_VALUE = {0: -1, 1: 0, 2: 1}


@dataclass
class EmotionHeadOutput:
    audio_emotion: list[int]
    context_emotion: list[int]
    source: str


class EmotionHeads:
    def __init__(self, model_dir: Path | None = None) -> None:
        self._enabled = False
        self._audio_arousal = None
        self._audio_valence = None
        self._context_arousal = None
        self._context_valence = None
        if model_dir is None:
            return
        if not model_dir.exists():
            return
        try:
            import xgboost as xgb

            def _load(name: str):
                p = model_dir / name
                if not p.exists():
                    return None
                m = xgb.Booster()
                m.load_model(str(p))
                return m

            self._audio_arousal = _load("audio_arousal_xgb.json")
            self._audio_valence = _load("audio_valence_xgb.json")
            self._context_arousal = _load("context_arousal_xgb.json")
            self._context_valence = _load("context_valence_xgb.json")
            self._enabled = all(
                x is not None
                for x in (
                    self._audio_arousal,
                    self._audio_valence,
                    self._context_arousal,
                    self._context_valence,
                )
            )
        except Exception:
            self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def predict(
        self,
        audio_features: list[float],
        context_features: list[float],
    ) -> EmotionHeadOutput | None:
        if not self._enabled:
            return None
        try:
            import xgboost as xgb

            xa = xgb.DMatrix(np.asarray([audio_features], dtype=float))
            xc = xgb.DMatrix(np.asarray([context_features], dtype=float))
            aa = int(self._audio_arousal.predict(xa)[0])
            av = int(self._audio_valence.predict(xa)[0])
            ca = int(self._context_arousal.predict(xc)[0])
            cv = int(self._context_valence.predict(xc)[0])
            return EmotionHeadOutput(
                audio_emotion=[TRI_CLASS_TO_VALUE.get(aa, 0), TRI_CLASS_TO_VALUE.get(av, 0)],
                context_emotion=[TRI_CLASS_TO_VALUE.get(ca, 0), TRI_CLASS_TO_VALUE.get(cv, 0)],
                source="trained_heads",
            )
        except Exception:
            return None
