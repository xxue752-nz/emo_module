from __future__ import annotations

from app.utils.audio_math import score_from_normalized


def score_consistency(
    audio_scores: dict[str, int],
    text_scores: dict[str, int],
    context_contradiction: int = 0,
) -> dict[str, int]:
    # Emotion consistency on continuous space:
    # align arousal-like and valence-like components from both modalities.
    audio_arousal = 0.55 * audio_scores["arousal"] + 0.45 * audio_scores["tension"]
    text_arousal = 0.7 * (100.0 - text_scores["certainty"]) + 0.3 * text_scores["denial_strength"]
    arousal_gap = abs(audio_arousal - text_arousal)

    # Audio valence proxy: higher stability and lower tension -> more positive.
    audio_valence = 0.65 * audio_scores["stability"] + 0.35 * (100.0 - audio_scores["tension"])
    text_valence = float(text_scores["text_valence"])
    valence_gap = abs(audio_valence - text_valence)

    emotion_consistency = 100.0 - (0.55 * arousal_gap + 0.45 * valence_gap)
    # Penalize contradiction vs recent context.
    emotion_consistency -= 0.25 * context_contradiction
    emotion_consistency = max(0.0, min(100.0, emotion_consistency))

    # Certainty consistency: compare hesitation/stability vs textual certainty profile.
    vocal_certainty = 0.6 * audio_scores["stability"] + 0.4 * (100 - audio_scores["hesitation"])
    textual_certainty = 0.8 * text_scores["certainty"] + 0.2 * (100 - text_scores["evasiveness"])
    certainty_gap = abs(vocal_certainty - textual_certainty)
    certainty_consistency = max(0.0, 100.0 - certainty_gap)
    certainty_consistency -= 0.35 * context_contradiction
    certainty_consistency = max(0.0, min(100.0, certainty_consistency))

    return {
        "emotion_consistency": score_from_normalized(emotion_consistency / 100),
        "certainty_consistency": score_from_normalized(certainty_consistency / 100),
    }
