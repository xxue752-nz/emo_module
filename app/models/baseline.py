from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UserBaseline:
    arousal: float = 45.0
    tension: float = 42.0
    stability: float = 58.0
    hesitation: float = 35.0
    certainty: float = 55.0
    initialized: bool = False

    def as_vector(self) -> dict[str, float]:
        return {
            "arousal": self.arousal,
            "tension": self.tension,
            "stability": self.stability,
            "hesitation": self.hesitation,
            "certainty": self.certainty,
        }


@dataclass
class BaselineStore:
    alpha: float = 0.25
    _profiles: dict[str, UserBaseline] = field(default_factory=dict)

    def get(self, user_id: str) -> UserBaseline:
        if user_id not in self._profiles:
            self._profiles[user_id] = UserBaseline()
        return self._profiles[user_id]

    def deviation(self, user_id: str, audio_scores: dict[str, int], text_scores: dict[str, int]) -> int:
        profile = self.get(user_id)
        vec = profile.as_vector()
        current = {
            "arousal": audio_scores["arousal"],
            "tension": audio_scores["tension"],
            "stability": audio_scores["stability"],
            "hesitation": audio_scores["hesitation"],
            "certainty": text_scores["certainty"],
        }
        gap = sum(abs(current[k] - vec[k]) for k in current) / len(current)
        return int(max(0, min(100, round(gap))))

    def update(self, user_id: str, audio_scores: dict[str, int], text_scores: dict[str, int]) -> None:
        p = self.get(user_id)
        if not p.initialized:
            p.arousal = float(audio_scores["arousal"])
            p.tension = float(audio_scores["tension"])
            p.stability = float(audio_scores["stability"])
            p.hesitation = float(audio_scores["hesitation"])
            p.certainty = float(text_scores["certainty"])
            p.initialized = True
            return

        a = self.alpha
        p.arousal = (1 - a) * p.arousal + a * audio_scores["arousal"]
        p.tension = (1 - a) * p.tension + a * audio_scores["tension"]
        p.stability = (1 - a) * p.stability + a * audio_scores["stability"]
        p.hesitation = (1 - a) * p.hesitation + a * audio_scores["hesitation"]
        p.certainty = (1 - a) * p.certainty + a * text_scores["certainty"]
