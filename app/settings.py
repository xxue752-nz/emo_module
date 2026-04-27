from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    baseline_alpha: float = 0.25
    max_context_items: int = 6
    xgb_model_path: Path = Path("models/fusion_xgb.json")
    asr_model_dir: Path = Path("models/asr/faster-whisper-tiny")
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_language: str = "en"
    asr_beam_size: int = 1
    nli_model_dir: Path = Path("models/nli/nli-minilm2-l6-h768-small")
    text_emotion_model_dir: Path = Path("models/text/emotion-distilroberta-small")
    emotion_head_model_dir: Path = Path("models/emotion_heads")
    audio_arousal_low: float = 45.0
    audio_arousal_high: float = 50.0
    audio_valence_low: float = 25.0
    audio_valence_high: float = 60.0
    context_arousal_low: float = 50.0
    context_arousal_high: float = 55.0
    context_valence_low: float = 45.0
    context_valence_high: float = 55.0
    context_audio_blend: float = 0.4


settings = Settings()
