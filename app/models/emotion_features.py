from __future__ import annotations


def build_audio_head_features(audio_scores: dict[str, int], text_scores: dict[str, int]) -> list[float]:
    arousal = float(audio_scores["arousal"])
    tension = float(audio_scores["tension"])
    stability = float(audio_scores["stability"])
    hesitation = float(audio_scores["hesitation"])
    certainty = float(text_scores["certainty"])
    text_valence = float(text_scores["text_valence"])
    denial = float(text_scores["denial_strength"])
    evasive = float(text_scores["evasiveness"])

    audio_arousal = 0.55 * arousal + 0.45 * tension
    audio_valence = 0.65 * stability + 0.35 * (100.0 - tension)
    stress = 0.5 * tension + 0.2 * hesitation + 0.3 * (100.0 - stability)
    speech_control = 0.5 * stability + 0.5 * (100.0 - hesitation)

    return [
        arousal,
        tension,
        stability,
        hesitation,
        certainty,
        text_valence,
        denial,
        evasive,
        audio_arousal,
        audio_valence,
        stress,
        speech_control,
    ]


def build_context_head_features(
    audio_scores: dict[str, int],
    text_scores: dict[str, int],
    contradiction: float,
) -> list[float]:
    text_valence = float(text_scores["text_valence"])
    certainty = float(text_scores["certainty"])
    denial = float(text_scores["denial_strength"])
    evasive = float(text_scores["evasiveness"])

    audio_arousal = 0.55 * float(audio_scores["arousal"]) + 0.45 * float(audio_scores["tension"])
    audio_valence = 0.65 * float(audio_scores["stability"]) + 0.35 * (100.0 - float(audio_scores["tension"]))
    text_arousal = 0.7 * (100.0 - certainty) + 0.3 * denial
    text_context_valence = text_valence - 25.0 * float(contradiction)
    contradiction_100 = float(contradiction) * 100.0

    return [
        text_valence,
        certainty,
        denial,
        evasive,
        contradiction_100,
        audio_arousal,
        audio_valence,
        text_arousal,
        text_context_valence,
        audio_arousal - text_arousal,
        audio_valence - text_context_valence,
    ]
